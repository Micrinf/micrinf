// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Helpers shared by the prefill kernels (prefill_*, experts_prefill, dense_prefill): the pf_ helpers, the glue
// helpers, the Gated DeltaNet fragment ops.
//
// Shared helpers of the prefill kernels (kernels/prefill_*.metal), compiled once per prefill library after the
// MLX prelude and the inlined MLX steel NAX header (src/prefill/kernels.rs). Names are prefixed pf_.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized_nax.h (qmm_t_nax_staged_impl), utils.h (log1p), steel/attn/kernels/steel_attention_nax.h, hadamard.h (hadamard_n), steel/gemm/kernels/steel_gemm_thin_nax.h, softmax.h, gated_delta_nax_ops.h)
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
// ===== prefill_mlx_header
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
// ===== prefill_hadamard_header
// MLX hadamard_n (hadamard.h) on a threadgroup buffer already loaded with the N values of one row: log2(N) / 4 radix-16
// stages then the final radix, float butterflies, rounding to half after every stage. i = thread index (N / 16 threads).
template <short N>
inline void pf_hadamard_tg(threadgroup half* buf, short i) {
  constexpr short max_radix = 16;
  constexpr short num_threads = N / max_radix;
  constexpr short logN = __builtin_ctz(N), logR = 4;
  constexpr short num_steps = logN / logR;
  constexpr short logFinal = logN % logR;
  constexpr short final_radix = 1 << logFinal;
  float xr[max_radix];
  short h = 1;
  for (short s = 0; s < num_steps; s++) {
    short k = i & (h - 1);
    short j = ((i - k) << logR) + k;
    for (short r = 0; r < max_radix; r++) xr[r] = buf[j + h * r];
    q4_radix<max_radix>(xr);
    for (short r = 0; r < max_radix; r++) buf[j + h * r] = half(xr[r]);
    h <<= logR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (final_radix > 1) {
    for (int t = 0; t < max_radix / final_radix; t++) {
      short index = i + t * num_threads;
      short k = index & (h - 1);
      short j = ((index - k) << logFinal) + k;
      for (short r = 0; r < final_radix; r++) xr[r] = buf[j + h * r];
      q4_radix<final_radix>(xr);
      for (short r = 0; r < final_radix; r++) buf[j + h * r] = half(xr[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// MLX hadamard_n (the radix-16 stages, then the final radix; float butterflies, half rounding after every stage) of
// one row held by one simdgroup in registers: lane l holds the V = N / 32 consecutive values l V .. l V + V - 1.
// Butterflies across lanes use simd_shuffle_xor; every butterfly is the same float a + b / a - b (a = the lower index)
// as q4_radix, in the same stage order, so the result equals pf_hadamard_tg bit for bit. N = 512 or 2048.
inline void pf_bfly_lane(thread float& v, ushort lane, ushort m) {
  float p = simd_shuffle_xor(v, m);
  v = (lane & m) ? p - v : v + p;
}
template <short V>
inline void pf_round(thread float* v) {
  for (short i = 0; i < V; i++) v[i] = float(half(v[i]));
}
template <short N>
inline void pf_hadamard_sg(thread float* v, ushort lane) {
  constexpr short V = N / 32;
  static_assert(N == 512 || N == 2048, "layouts below");
  // stage 1 (h = 1): groups of 16 consecutive values, in registers
  for (short g = 0; g < V / 16; g++) q4_radix<16>(v + 16 * g);
  pf_round<V>(v);
  if (N == 512) {
    // stage 2 (h = 16): value 256 b + 16 r + k sits in lane 16 b + r, register k: r = lane bits 0..3
    for (short i = 0; i < V; i++)
      for (ushort m = 1; m < 16; m <<= 1) pf_bfly_lane(v[i], lane, m);
    pf_round<V>(v);
    // final radix 2 (h = 256): value 256 r + k in lane 16 r + k / 16
    for (short i = 0; i < V; i++) pf_bfly_lane(v[i], lane, 16);
    pf_round<V>(v);
  } else {
    // stage 2 (h = 16): value 256 b + 16 r + k sits in lane 4 b + r / 4, register 16 (r % 4) + k: r bits 0, 1 are
    // register groups, r bits 2, 3 lane bits 0, 1
    for (short k = 0; k < 16; k++) {
      for (short hh = 1; hh < 4; hh <<= 1)
        for (short g = 0; g < 4; g++)
          if (!(g & hh)) {
            float a = v[16 * g + k], b = v[16 * (g + hh) + k];
            v[16 * g + k] = a + b;
            v[16 * (g + hh) + k] = a - b;
          }
    }
    for (short i = 0; i < V; i++) {
      pf_bfly_lane(v[i], lane, 1);
      pf_bfly_lane(v[i], lane, 2);
    }
    pf_round<V>(v);
    // final radix 8 (h = 256): value 256 r + k in lane 4 r + k / 64: r = lane bits 2..4
    for (short i = 0; i < V; i++) {
      pf_bfly_lane(v[i], lane, 4);
      pf_bfly_lane(v[i], lane, 8);
      pf_bfly_lane(v[i], lane, 16);
    }
    pf_round<V>(v);
  }
}

// ===== prefill_deltanet_ops_lib
// From MLX 0.32.5 mlx/backend/metal/kernels/gated_delta_nax_ops.h (the macros and MMA helpers that
// gated_delta_fused_nax uses), verbatim.
#define AT_NAX(TILE, IDX) TILE.elems()[IDX]
#define SUB_NAX(TILE0, TILE1, TILE2)                                \
  {                                                                 \
    STEEL_PRAGMA_UNROLL                                             \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerTile; _i++) { \
      AT_NAX(TILE0, _i) = AT_NAX(TILE1, _i) - AT_NAX(TILE2, _i);    \
    }                                                               \
  }
#define SCALE_NAX(TILE0, S)                                         \
  {                                                                 \
    STEEL_PRAGMA_UNROLL                                             \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerTile; _i++) { \
      AT_NAX(TILE0, _i) *= (S);                                     \
    }                                                               \
  }
#define SCALE_ROW_NAX(TILE0, S)                                            \
  {                                                                        \
    STEEL_PRAGMA_UNROLL                                                    \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerTile; _i++) {        \
      const short _w = _i % mlx::steel::BaseNAXFrag::kElemsPerFrag;        \
      AT_NAX(TILE0, _i) *=                                                 \
          metal::fast::exp((S)[mlx::steel::BaseNAXFrag::get_coord(_w).y]); \
    }                                                                      \
  }
#define SCALE_BETA_NAX(TILE0, BETA2)                                \
  {                                                                 \
    STEEL_PRAGMA_UNROLL                                             \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerTile; _i++) { \
      const short _w = _i % mlx::steel::BaseNAXFrag::kElemsPerFrag; \
      AT_NAX(TILE0, _i) *= (BETA2)[_w >> 2];                        \
    }                                                               \
  }
#define SCALE2_NAX(TILE0, GAMMA)                                              \
  {                                                                           \
    STEEL_PRAGMA_UNROLL                                                       \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerTile; _i++) {           \
      const short _w = _i % mlx::steel::BaseNAXFrag::kElemsPerFrag;           \
      const short _fm = mlx::steel::BaseNAXFrag::get_coord(_w).y;             \
      AT_NAX(TILE0, _i) *= metal::fast::exp((GAMMA)[(C) - 1] - (GAMMA)[_fm]); \
    }                                                                         \
  }
#define SCALE_TRI_NAX(TILE0, GAMMA)                                            \
  {                                                                            \
    STEEL_PRAGMA_UNROLL                                                        \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerFrag; _i++) {            \
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); /* {fn, fm} */ \
      AT_NAX(TILE0, _i) *= (_c.x > _c.y)                                       \
          ? 0.f                                                                \
          : metal::fast::exp((GAMMA)[_c.y] - (GAMMA)[_c.x]);                   \
    }                                                                          \
  }
#define SCALE_TRIEQ_NAX1(TILE0, BETA)                                          \
  {                                                                            \
    STEEL_PRAGMA_UNROLL                                                        \
    for (short _i = 0; _i < decltype(TILE0)::kElemsPerFrag; _i++) {            \
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); /* {fn, fm} */ \
      AT_NAX(TILE0, _i) *= (_c.x >= _c.y) ? 0.f : (BETA)[_i >> 2];             \
    }                                                                          \
  }

namespace mlx {
namespace steel {
template <
    typename CType,
    typename AType,
    typename BType,
    bool transpose_a = false,
    bool transpose_b = false,
    mpp::tensor_ops::matmul2d_descriptor::mode Mode =
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>
METAL_FUNC static constexpr void mma(
    thread BaseNAXFrag::dtype_frag_t<CType>& C,
    const thread BaseNAXFrag::dtype_frag_t<AType>& A0,
    const thread BaseNAXFrag::dtype_frag_t<AType>& A1,
    metal::bool_constant<transpose_a>,
    const thread BaseNAXFrag::dtype_frag_t<BType>& B0,
    const thread BaseNAXFrag::dtype_frag_t<BType>& B1,
    metal::bool_constant<transpose_b>) {
  // M=16, N=16, K=32: A and B each two K-fragments, single 16x16 C.
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32, transpose_a, transpose_b, true, Mode);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

  using ct_a_t = decltype(gemm_op.template get_left_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());
  using ct_b_t = decltype(gemm_op.template get_right_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());

  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
  auto ct_b =
      gemm_op
          .template get_right_input_cooperative_tensor<AType, BType, CType>();
  auto ct_c =
      gemm_op
          .template get_destination_cooperative_tensor<ct_a_t, ct_b_t, CType>();

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    ct_a[i] = A0[i];
    ct_a[BaseNAXFrag::kElemsPerFrag + i] = A1[i];
    ct_b[i] = B0[i];
    ct_b[BaseNAXFrag::kElemsPerFrag + i] = B1[i];
    ct_c[i] = C[i];
  }

  gemm_op.run(ct_a, ct_b, ct_c);

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    C[i] = ct_c[i];
  }
}

template <
    typename CType,
    typename AType,
    typename BType,
    bool transpose_a,
    bool transpose_b,
    mpp::tensor_ops::matmul2d_descriptor::mode Mode =
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>
METAL_FUNC static constexpr void mma(
    thread BaseNAXFrag::dtype_frag_t<CType>& C,
    const thread BaseNAXFrag::dtype_frag_t<AType>& A,
    metal::bool_constant<transpose_a>,
    const thread BaseNAXFrag::dtype_frag_t<BType>& B,
    metal::bool_constant<transpose_b>) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, transpose_a, transpose_b, true, Mode);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

  using ct_a_t = decltype(gemm_op.template get_left_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());
  using ct_b_t = decltype(gemm_op.template get_right_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());

  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
  auto ct_b =
      gemm_op
          .template get_right_input_cooperative_tensor<AType, BType, CType>();
  auto ct_c =
      gemm_op
          .template get_destination_cooperative_tensor<ct_a_t, ct_b_t, CType>();

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    ct_a[i] = A[i];
    ct_b[i] = B[i];
    ct_b[BaseNAXFrag::kElemsPerFrag + i] = 0.0;
    ct_c[i] = C[i];
    ct_c[BaseNAXFrag::kElemsPerFrag + i] = 0.0;
  }

  gemm_op.run(ct_a, ct_b, ct_c);

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    C[i] = ct_c[i];
  }
}

template <
    typename CType,
    typename AType,
    typename BType,
    bool transpose_a = false,
    bool transpose_b = false,
    mpp::tensor_ops::matmul2d_descriptor::mode Mode =
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>
METAL_FUNC static constexpr void mman(
    thread BaseNAXFrag::dtype_frag_t<CType>& Cn0,
    thread BaseNAXFrag::dtype_frag_t<CType>& Cn1,
    const thread BaseNAXFrag::dtype_frag_t<AType>& A,
    metal::bool_constant<transpose_a>,
    const thread BaseNAXFrag::dtype_frag_t<BType>& Bn0,
    const thread BaseNAXFrag::dtype_frag_t<BType>& Bn1,
    metal::bool_constant<transpose_b>) {
  // M=16, N=32, K=16: single A (K=16), B and C two N-fragments each.
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, transpose_a, transpose_b, true, Mode);

  // Create matmul op
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;

  using ct_a_t = decltype(gemm_op.template get_left_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());
  using ct_b_t = decltype(gemm_op.template get_right_input_cooperative_tensor<
                          AType,
                          BType,
                          CType>());

  // Create matmul operands in registers
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
  auto ct_b =
      gemm_op
          .template get_right_input_cooperative_tensor<AType, BType, CType>();

  // Create matmul output in register
  auto ct_c =
      gemm_op
          .template get_destination_cooperative_tensor<ct_a_t, ct_b_t, CType>();

  // Load A in to left operand registers
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[BaseNAXFrag::kElemsPerFrag + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[BaseNAXFrag::kElemsPerFrag + i] = Cn1[i];
  }

  // Do matmul
  gemm_op.run(ct_a, ct_b, ct_c);

  // Copy out results
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[BaseNAXFrag::kElemsPerFrag + i];
  }
}

} // namespace steel
} // namespace mlx

#define MM16x16x16(C, CO, A, TA, AO, B, TB, BO)              \
  mlx::steel::mma<                                           \
      typename decltype(C)::elem_type,                       \
      typename decltype(A)::elem_type,                       \
      typename decltype(B)::elem_type,                       \
      TA,                                                    \
      TB,                                                    \
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply>( \
      C.frag_at(0, (CO)),                                    \
      A.frag_at(0, (AO)),                                    \
      metal::bool_constant<TA>{},                            \
      B.frag_at(0, (BO)),                                    \
      metal::bool_constant<TB>{});

#define MMA16x16x16(C, CO, A, TA, AO, B, TB, BO)                        \
  mlx::steel::mma<                                                      \
      typename decltype(C)::elem_type,                                  \
      typename decltype(A)::elem_type,                                  \
      typename decltype(B)::elem_type,                                  \
      TA,                                                               \
      TB,                                                               \
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>( \
      C.frag_at(0, (CO)),                                               \
      A.frag_at(0, (AO)),                                               \
      metal::bool_constant<TA>{},                                       \
      B.frag_at(0, (BO)),                                               \
      metal::bool_constant<TB>{});

#define MMA16x16x32(C, CO, A, TA, AO, B, TB, BO)                        \
  mlx::steel::mma<                                                      \
      typename decltype(C)::elem_type,                                  \
      typename decltype(A)::elem_type,                                  \
      typename decltype(B)::elem_type,                                  \
      TA,                                                               \
      TB,                                                               \
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>( \
      C.frag_at(0, (CO)),                                               \
      A.frag_at(0, (AO)),                                               \
      A.frag_at(0, (AO) + 1),                                           \
      metal::bool_constant<TA>{},                                       \
      B.frag_at(0, (BO)),                                               \
      B.frag_at(0, (BO) + 1),                                           \
      metal::bool_constant<TB>{});

#define MM16x32x16(C, CO, A, TA, AO, B, TB, BO)              \
  mlx::steel::mman<                                          \
      typename decltype(C)::elem_type,                       \
      typename decltype(A)::elem_type,                       \
      typename decltype(B)::elem_type,                       \
      TA,                                                    \
      TB,                                                    \
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply>( \
      C.frag_at(0, (CO)),                                    \
      C.frag_at(0, (CO) + 1),                                \
      A.frag_at(0, (AO)),                                    \
      metal::bool_constant<TA>{},                            \
      B.frag_at(0, (BO)),                                    \
      B.frag_at(0, (BO) + 1),                                \
      metal::bool_constant<TB>{});

#define MMA16x32x16(C, CO, A, TA, AO, B, TB, BO)                        \
  mlx::steel::mman<                                                     \
      typename decltype(C)::elem_type,                                  \
      typename decltype(A)::elem_type,                                  \
      typename decltype(B)::elem_type,                                  \
      TA,                                                               \
      TB,                                                               \
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>( \
      C.frag_at(0, (CO)),                                               \
      C.frag_at(0, (CO) + 1),                                           \
      A.frag_at(0, (AO)),                                               \
      metal::bool_constant<TA>{},                                       \
      B.frag_at(0, (BO)),                                               \
      B.frag_at(0, (BO) + 1),                                           \
      metal::bool_constant<TB>{});


