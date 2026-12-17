// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: unary_ops.h (Sigmoid and other element-wise functors), quantized.h (qmv_fast), hadamard.h, gemv.h, rms_norm.metal)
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
// Shared helpers of the engine's own kernels (kernels/*.metal bodies). Compiled once per library after the
// mlx_kernel.rs prelude (and after MLX's own utils.h when the bodies run under mx.fast.metal_kernel, so every name
// here is prefixed q4_ to avoid clashes).
//
// Element-wise functors are copied from MLX 0.32.5 (mlx/backend/metal/kernels/unary_ops.h): an MLX op on fp16
// computes in fp16 with these exact expressions, so the fused kernels below reproduce the unfused op sequence of
// the reference bit for bit as long as every op's fp16 rounding is kept.

template <typename T>
inline T q4_sigmoid(T x) {  // MLX Sigmoid
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
template <typename T>
inline T q4_sign(T x) {  // MLX Sign (float types)
  return (x > T(0)) - (x < T(0));
}
// silu as the MLX reference writes it: x * sigmoid(x), two fp16 ops
inline half q4_silu(half x) {
  return x * q4_sigmoid(x);
}

constant constexpr float q4_finite_min = -3.40282346638528859811704183484516925e+38f;  // MLX Limits<float>::finite_min

// ---------------------------------------------------------------- MLX affine qmv_fast pieces (quantized.h)
// load_vector<half, float, values_per_thread, bits> for bits 8 and 4: returns sum(x), fills x_thread (4-bit: x scaled
// by 1, 1/16, 1/256, 1/4096 so the nibble masks need no shifts)
template <int VPT, int BITS, typename XF>
inline float q4_load_vector(XF xf, int base, thread float* x_thread) {
  float sum = 0;
  if (BITS == 4) {
    for (int i = 0; i < VPT; i += 4) {
      half x0 = xf(base + i), x1 = xf(base + i + 1), x2 = xf(base + i + 2), x3 = xf(base + i + 3);
      sum += float(x0) + float(x1) + float(x2) + float(x3);
      x_thread[i] = x0;
      x_thread[i + 1] = x1 / 16.0f;
      x_thread[i + 2] = x2 / 256.0f;
      x_thread[i + 3] = x3 / 4096.0f;
    }
  } else {
    for (int i = 0; i < VPT; i++) {
      half xi = xf(base + i);
      sum += xi;
      x_thread[i] = xi;
    }
  }
  return sum;
}

template <int VPT, int BITS>
inline float q4_qdot(const device uint8_t* w, const thread float* x_thread, float scale, float bias, float sum) {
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

// One simdgroup of MLX qmv_fast (affine, group 128, results_per_simdgroup 4, packs_per_thread 2): the 4 output rows
// rows[0..3] of W (u32 [N, K * BITS / 32]) times x (read through xf(i) -> half). result[r] holds the simd_sum'd dot
// product of rows[r] (float). Per-row arithmetic is independent of which rows are grouped, so callers may pick any 4
// rows (consecutive in MLX).
template <int K, int BITS, typename XF>
inline void q4_qmv_rows(const device uint32_t* w, const device half* scales, const device half* biases, XF xf,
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
  float x_thread[values_per_thread];
  for (int r = 0; r < 4; r++) result[r] = 0;
  for (int k = 0; k < K; k += block_size) {
    float sum = q4_load_vector<values_per_thread, BITS>(xf, k + simd_lid * values_per_thread, x_thread);
    for (int r = 0; r < 4; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_vec_size_w + k * bytes_per_pack / pack_factor;
      float s = scales[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float b = biases[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      result[r] += q4_qdot<values_per_thread, BITS>(wl, x_thread, s, b, sum);
    }
  }
  for (int r = 0; r < 4; r++) result[r] = simd_sum(result[r]);
}

// x readers for q4_qmv_rows
struct q4_x_plain {
  const device half* x;
  half operator()(int i) const { return x[i]; }
};

// MLX hadamard.h radix_func: in-register Hadamard of R (power of two) floats
template <short R>
inline void q4_radix(thread float* x) {
  constexpr short logR = __builtin_ctz(R);
  short h = 1;
  for (short s = 0; s < logR; s++) {
    for (short i = 0; i < R / 2; i++) {
      short k = i & (h - 1);
      short j = ((i - k) << 1) + k;
      float a = x[j];
      float b = x[j + h];
      x[j] = a + b;
      x[j + h] = a - b;
    }
    h <<= 1;
  }
}

// MLX GEMVKernel::run (gemv.h, non-transposed, no axpby) for one threadgroup: y[N] = W[N, K] x with x read through
// xf(i) -> half. tgp_memory: BN * (BM SM TM + TM) floats.
template <int K, int N, int BM, int BN, int SM, int SN, int TM, int TN, typename XF>
inline void q4_gemv(const device half* w, XF xf, device half* y, threadgroup float* tgp_memory, uint tgx, uint simd_gid,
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

// 1/rms of the 4 hyper-connection streams of 2048 values in x, exactly as MLX rms_single_row computes them for
// rms_norm over [4, 2048] (512 threads per row, 4 values each, simd sums of 32 consecutive threads, then the simd sum
// of the 16 partials), computed by NSG simdgroups of any threadgroup (each emulates some of the 64 row-simdgroups).
// Ends with a threadgroup barrier; inv[s] valid for every thread.
template <int NSG>
inline void q4_hyper_inv(const device half* x, threadgroup float* part, threadgroup float* inv, uint sg, uint lane) {
  for (uint p = sg; p < 64; p += NSG) {
    const device half* xr = x + (p / 16) * 2048 + (32 * (p % 16) + lane) * 4;
    float acc = 0;
    float thread_x[4];
    for (int i = 0; i < 4; i++) {
      thread_x[i] = xr[i];
      acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (lane == 0) part[p] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    for (int s = 0; s < 4; s++) {
      float a = simd_sum(lane < 16 ? part[s * 16 + lane] : 0.0f);
      if (lane == 0) inv[s] = metal::precise::rsqrt(a / 2048 + 1e-6f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// hn[i] = fp16(x[i] / rms(stream) * (1 + w[i])) on the fly (reference Model::rms with group 2048), inv from q4_hyper_inv
struct q4_x_hn {
  const device half* x;
  const device half* nw;
  const threadgroup float* inv;
  half operator()(int i) const {
    float n = float(x[i]) * inv[i / 2048];
    return static_cast<half>(n * (1.0f + float(nw[i])));
  }
};

// q4_qmv_rows split over SPLIT simdgroups of a threadgroup, bit-identical: simdgroup j computes the per-lane qdot
// terms of the K blocks kb = j (mod SPLIT) into threadgroup memory, then simdgroup 0 adds them in block order (the
// sequential per-lane accumulation of MLX qmv_fast) and simd-sums. buf: (K / block) * 4 * 32 floats. Only simdgroup 0's
// result[] is valid. Contains a threadgroup barrier (call from every thread).
template <int K, int BITS, int SPLIT, typename XF>
inline void q4_qmv_rows_split(const device uint32_t* w, const device half* scales, const device half* biases, XF xf,
                              const thread uint* rows, uint sg, uint simd_lid, threadgroup float* buf, thread float* result) {
  constexpr int pack_factor = 32 / BITS;
  constexpr int bytes_per_pack = 4;
  constexpr int values_per_thread = pack_factor * 2;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = 128 / values_per_thread;
  constexpr int in_vec_size_w = K * bytes_per_pack / pack_factor;
  constexpr int in_vec_size_g = K / 128;
  constexpr int NB = K / block_size;
  const device uint8_t* ws = (const device uint8_t*)w + simd_lid * 2 * bytes_per_pack;
  const int soff = simd_lid / scale_step_per_thread;
  float x_thread[values_per_thread];
  for (int kb = sg; kb < NB; kb += SPLIT) {
    int k = kb * block_size;
    float sum = q4_load_vector<values_per_thread, BITS>(xf, k + simd_lid * values_per_thread, x_thread);
    for (int r = 0; r < 4; r++) {
      const device uint8_t* wl = ws + size_t(rows[r]) * in_vec_size_w + k * bytes_per_pack / pack_factor;
      float s = scales[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      float b = biases[size_t(rows[r]) * in_vec_size_g + soff + k / 128];
      buf[(kb * 4 + r) * 32 + simd_lid] = q4_qdot<values_per_thread, BITS>(wl, x_thread, s, b, sum);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    for (int r = 0; r < 4; r++) {
      float acc = 0;
      for (int kb = 0; kb < NB; kb++) acc += buf[(kb * 4 + r) * 32 + simd_lid];
      result[r] = simd_sum(acc);
    }
  }
}

// ---------------------------------------------------------------- INT8 KV cache (template parameter KQ)
// KQ = 0: the cache rows are HD fp16 values (row = 2 HD bytes). KQ = 32 / 64: symmetric INT8 with one fp16 scale per
// group of KQ values: row = HD int8 values, then HD / KQ fp16 scales (HD + 2 HD / KQ bytes). Quantized when a row is
// appended: s = fp16(absmax / 127), q = clamp(rint(x / s), -127, 127) (round to nearest even; q = 0 when s = 0);
// every reader sees the fp16 value fp16(float(q) * float(s)) (the float product is exact: one rounding). Layout of a
// cache: [NKV][CAP][row].
// ---------------------------------------------------------------- paged KV (template parameter LP)
// The pool is cut into pages of P = 1 << LP tokens; a sequence's page table pt maps its logical page to a physical
// page (rows [p P, p P + P) of every pool buffer). LP = 0: no table, the row is the position (contiguous layout).
template <int LP>
inline int kv_row(const device int* pt, int t) {
  if constexpr (LP == 0) return t;
  else return (pt[t >> LP] << LP) | (t & ((1 << LP) - 1));
}
// pooled indexer group g (tokens 4 g .. 4 g + 3) -> physical group row
template <int LP>
inline int kv_grp(const device int* pt, int g) {
  if constexpr (LP == 0) return g;
  else return (pt[g >> (LP - 2)] << (LP - 2)) | (g & ((1 << (LP - 2)) - 1));
}
template <int HD, int KQ>
inline constexpr int q4_kv_row() {
  return KQ == 0 ? 2 * HD : HD + 2 * (HD / KQ);
}
inline half q4_kv_deq(char q, half s) {
  return half(float(q) * float(s));
}
// One lane's 4 consecutive values x of dims 4 l .. 4 l + 3 of a row: the KQ / 4 lanes of a group must be consecutive
// lanes of one simdgroup and all call this (absmax by simd shuffles).
template <int HD, int KQ>
inline void q4_kv8_put4(device char* row, uint l, half4 x) {
  static_assert(KQ == 32 || KQ == 64, "KV group");
  float4 v = float4(x);
  float a = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)), metal::max(metal::abs(v.z), metal::abs(v.w)));
  for (ushort m = 1; m < KQ / 4; m <<= 1) a = metal::max(a, simd_shuffle_xor(a, m));
  half s = half(metal::precise::divide(a, 127.0f));
  float sf = float(s);
  char4 q = char4(0);
  if (sf > 0) {
    for (int k = 0; k < 4; k++) q[k] = char(metal::clamp(metal::rint(metal::precise::divide(v[k], sf)), -127.0f, 127.0f));
  }
  *(device char4*)(row + 4 * l) = q;
  if ((4 * l) % KQ == 0) ((device half*)(row + HD))[4 * l / KQ] = s;
}
// 8 values at dims d .. d + 7 of an INT8 row (d a multiple of 8): fp16, as q4_kv_deq
template <int HD, int KQ>
inline void q4_kv8_get8(const device char* row, int d, thread half* out) {
  const uint2 raw = *(const device uint2*)(row + d);
  const half s = ((const device half*)(row + HD))[d / KQ];
  const char4 a = as_type<char4>(raw.x), b = as_type<char4>(raw.y);
  for (int k = 0; k < 4; k++) {
    out[k] = q4_kv_deq(a[k], s);
    out[4 + k] = q4_kv_deq(b[k], s);
  }
}
