// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: gated_delta_nax_ops.h and the gated_delta_fused_nax kernel)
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
// Prefill Gated DeltaNet (reference Model::deltanet for S > 1 tokens): kPfGdnPrep (conv1d + silu + q/k l2norm + gates),
// kPfGdnChunk (chunked delta rule = MLX gated_delta_fused_nax), kPfGdnOut (RMSNormGated). MLX-style bodies wrapped
// by src/prefill/kernels.rs; kPfGdnOps is an extra header (only in libraries that hold kPfGdnChunk: it defines
// macros and mlx::steel::mma / mman overloads).
//
// ===== kPfGdnOps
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


// ===== kPfGdnChunk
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

// ===== kPfGdnPrep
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

// ===== kPfGdnOut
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

// ===== kPfGdnPre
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
// ===== kPfGdnScan
  // Part 2 (kPfGdnPre): threadgroup (w, h) walks the steps of v head h for its value columns 32 w ..; simdgroup sg holds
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
