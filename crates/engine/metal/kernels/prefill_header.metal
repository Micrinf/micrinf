// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized_nax.h (qmm_t_nax_staged_impl), utils.h (log1p), steel/attn/kernels/steel_attention_nax.h)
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
// Shared helpers of the prefill kernels (kernels/prefill_*.metal), compiled once per prefill library after the
// MLX prelude and the inlined MLX steel NAX header (src/prefill/kernels.rs). Names are prefixed pf_.
//
// ===== kPfHeader
// MLX utils.h log1p with the precise log: MLX's own metallib (binary / unary ops) evaluates exp / log precisely,
// unlike runtime-compiled custom kernels (Fast functions), so ops replacing MLX built-ins use metal::precise.
inline float pf_log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::max()) return metal::numeric_limits<float>::max();
  if (xp1 == 1.0f) return x;
  return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
}
// MLX Sigmoid (unary_ops.h)
template <typename T>
inline T pf_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// ---------------------------------------------------------------- MLX qmm_t_nax_staged_impl (quantized_nax.h, 0.32.5)
// for affine 8-bit g128 with T = half, ported verbatim except: bits fixed to 8 (pack_factor 1, one byte per value),
// K / N compile-time, no batching (body of kPfQ8Gemm, kernels/prefill_gemm.metal).
template <short BROWS, short BCOLS, short dst_ld, short tgp_size>
struct PfQ8LoaderStaged {
  static constant constexpr short n_reads = (BCOLS * BROWS) / tgp_size;
  static constant constexpr short n_words = n_reads / 4;
  static_assert(BCOLS * BROWS >= tgp_size && n_words * 4 == n_reads, "Every thread loads whole words");
  static_assert(n_reads <= 128 && n_reads <= BCOLS, "A thread's values must lie in one row and quantization group");
  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device half* scales;
  const device half* biases;
  uint32_t raw[n_words];
  half scale;
  half bias;

  PfQ8LoaderStaged(const device uint8_t* src_, const device half* scales_, const device half* biases_, const int src_ld,
                   ushort simd_group_id, ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS),
        bj((n_reads * thread_idx) % BCOLS),
        src(src_ + bi * src_ld + bj),
        scales(scales_ + bi * src_ld / 128),
        biases(biases_ + bi * src_ld / 128) {}

  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + k);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) raw[i] = p[i];
    const int g = (k + bj) / 128;
    scale = scales[g];
    bias = biases[g];
  }

  void store(threadgroup half* dst) const thread {
    constexpr short n_vals = n_reads;
    half v[n_vals];
    uint8_t b[n_words * 4];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words * 4; i++) b[i] = uint8_t(raw[i / 4] >> (8 * (i % 4)));
    const float s = float(scale);
    const float bb = float(bias);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i++) v[i] = static_cast<half>(s * b[i] + bb);
    dst += bi * dst_ld + bj;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) *(threadgroup vec<half, 8>*)(dst + i) = *(thread vec<half, 8>*)(v + i);
  }
};

// fp16 weights [N, K] (no dequant): same fetch / store interface as PfQ8LoaderStaged
template <short BROWS, short BCOLS, short dst_ld, short tgp_size>
struct PfF16LoaderStaged {
  static constant constexpr short n_reads = (BCOLS * BROWS) / tgp_size;
  static constant constexpr short n_vec = n_reads / 8;
  static_assert(n_vec * 8 == n_reads, "whole 16-byte loads");
  const short thread_idx;
  const short bi;
  const short bj;
  const device half* src;
  vec<half, 8> raw[n_vec];
  PfF16LoaderStaged(const device half* src_, const int src_ld, ushort simd_group_id, ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS),
        bj((n_reads * thread_idx) % BCOLS),
        src(src_ + bi * src_ld + bj) {}
  void fetch(const int k) thread {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vec; i++) raw[i] = *(const device vec<half, 8>*)(src + k + i * 8);
  }
  void store(threadgroup half* dst) const thread {
    dst += bi * dst_ld + bj;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vec; i++) *(threadgroup vec<half, 8>*)(dst + i * 8) = raw[i];
  }
};

template <int K, int N, int BM, int BK, int BN, int SM, bool Q8>
METAL_FUNC void pf_mm_t_nax_staged(const device void* w, const device half* scales, const device half* biases,
                                   const device half* x, device half* y, threadgroup half* Ws, const int M, uint3 tid,
                                   uint simd_gid, uint simd_lid) {
  static_assert(BK == 64 && BN == 64, "64-column tiles");
  constexpr int BK_padded = (BK + 8);
  constexpr int tile_size = BN * BK_padded;
  using loader_w_t = metal::conditional_t<Q8, PfQ8LoaderStaged<BN, BK, BK_padded, (BM / SM) * 32>,
                                          PfF16LoaderStaged<BN, BK, BK_padded, (BM / SM) * 32>>;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<half>;
  const int K_g = K / 128;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  loader_w_t loader_w = [&]() {
    if constexpr (Q8)
      return loader_w_t((const device uint8_t*)w + y_col * K, scales + y_col * K_g, biases + y_col * K_g, K, simd_gid, simd_lid);
    else
      return loader_w_t((const device half*)w + y_col * K, K, simd_gid, simd_lid);
  }();
  const int tile_rows = min(BM, M - y_row);
  constexpr int TM = SM / 16;
  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device half* x0[TM];
  const device half* x1[TM];
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; m++) {
    const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
    x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
    x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
  }
  NAXTile<float, TM, BN / 16> Dtile;
  Dtile.clear();
  vec<half, 4> a_cur[BK / 16][TM][2];
  vec<half, 4> a_next[BK / 16][TM][2];
  loader_w.fetch(0);
  loader_w.store(Ws);
  if (rows > 0) {
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<half, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<half, 4>*)(x1[m] + s * 16);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0, it = 0; k < K; k += BK, it++) {
    const bool more = k + BK < K;
    if (more) loader_w.fetch(k + BK);
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<half, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<half, 4>*)(x1[m] + kn + s * 16);
        }
      }
      const threadgroup half* ws = Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          const threadgroup half* p0 = ws + (j * 16) * BK_padded + s * 16;
          const threadgroup half* p1 = p0 + 16 * BK_padded;
          frag_t b0;
          frag_t b1;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const vec<half, 4> u0 = *(const threadgroup vec<half, 4>*)(p0 + h * 8 * BK_padded);
            const vec<half, 4> u1 = *(const threadgroup vec<half, 4>*)(p1 + h * 8 * BK_padded);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            frag_t a;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              a[c] = a_cur[s][m][0][c];
              a[4 + c] = a_cur[s][m][1][c];
            }
            BaseNAXFrag::mma(Dtile.frag_at(m, j), Dtile.frag_at(m, j + 1), a, metal::bool_constant<false>{}, b0, b1,
                             metal::bool_constant<true>{});
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }
      }
    }
    if (more) loader_w.store(Ws + ((it + 1) & 1) * tile_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (rows <= 0) return;
  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
  if (rows == SM) Dtile.store(y, N);
  else Dtile.store_safe(y, N, short2(BN, rows));
}

// ---------------------------------------------------------------- MLX steel attention (steel_attention_nax.h) ops
struct PfMaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct PfSumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct PfMulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct PfExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};
