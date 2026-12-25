// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Dense products of a prefill chunk: trellis tensors on the matrix units (and dequantized to fp16), fp16 GEMMs, the
// INT8 GEMM, the thin GEMM.
//
// Prefill dense INT8 GEMM (MLX affine 8-bit g128) on the M5 neural accelerators (NAX tiles of the inlined MLX steel
// nax.h, kernels/nax.metal). MLX-style body, wrapped by src/prefill/kernels.rs (header: nax_header +
// prefill_mlx_header, kernels/prefill_header.metal).
//
// Design notes (measured on the M5, interleaved with MLX's quantized matmul):
// * The pure-MMA ceiling of this tile structure (16x32x16 NAX MMAs from threadgroup B fragments) is ~14 TFLOP/s;
//   MLX's staged qmm reaches ~12.9 (92 %). A hand-written variant with uint4 weight fetches, half4 stores and the
//   activation fragments built once per 16-column slice was 7-10 % slower than MLX at the same tile shape; larger
//   tiles (BM 128: TM 2 doubles the prefetched activation registers) and activation tiles in threadgroup memory
//   (coalesced loads, needed for WN > 1) were slower still (5-12 TFLOP/s). fma / vector uchar4 dequant: no gain.
// * So the kernel is MLX's own staged structure (pf_mm_t_nax_staged in prefill_mlx_header, a verbatim port specialised
//   to 8-bit / half / compile-time K, N): bit-identical to mx.quantized_matmul for M > 16 and at MLX's speed. The gain
//   for prefill comes from what surrounds it (no host syncs, fused epilogues, concurrent dispatch), not the GEMM.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized_nax.h (affine_qmm_t_nax), steel/gemm/kernels/steel_gemm_thin_nax.h (gemm_thin_nax))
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
// ===== dense_trellis_decode_prefill
  // W[N][K] fp16 = (CB[state] * scale) H diag(signs) of a rows4 C8 tensor (rows N0 .. N - 1: a second tensor with the
  // signs K further on): row r = signs * H (value * scale), f32 then one fp16 rounding (bit-identical with c8.rs
  // `embed_row`). One threadgroup of 256 per row: grid (N * 256, 1, 1), threadgroup (256, 1, 1).
  // (CK: the bits per weight; a fused pair of two rates: the second's shifted left by 4, see c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, V = K / 256;
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
  const device char* sgn = (const device char*)sg_ + (row >= N0 ? K : 0);
  const float scl = sc[row];
  float v[V];
  if (B2 == 0 || row < N0) {
    c8_deq_vals<CC, S, V>(c8_row4<CC::NW, S>(w, row), scl, tid, v);
  } else {
    using C2 = DenseCodec<B2>;
    c8_deq_vals<C2, S, V>(c8_row4<C2::NW, S>(w + size_t(N0) * S * CC::NW, row - N0), scl, tid, v);
  }
  c8_fwht<K, 256>(v, tmp, tid);
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < V; ++j) {
    const uint i = tid * V + j;
    out[size_t(row) * K + i] = half(v[j] * float(sgn[i]));
  }
// ===== dense_trellis_rotate_prefill
  // x' = H (signs * x) of rows r < prm[0] of x [rows][K] for NT tensors (tensor t: signs sg_ + t K) into xr
  // [rows][NT][K]: dense_trellis_rotate XF 0's arithmetic, columns in dense_trellis_matmul_prefill_nax's K block order
  // (column blk 64 + q holds x' column (sb SB + q / (4 QB)) 128 + qq 4 QB + q % (4 QB)). Grid (NT * 256, rows, 1),
  // threadgroup (256, 1, 1).
  threadgroup half2 xs[(K / 128) * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  if (int(r) >= prm[0]) return;
  c8_rotate<K, 256>(c8_x_plain{x + size_t(r) * K}, (const device char*)sg_ + t * K, xs, tmp, tid);
  device half* o = xr + (size_t(r) * NT + t) * K;
  const threadgroup half* xh = (const threadgroup half*)xs;
  constexpr uint S = K / 128, SB = S < 16 ? S : 16, QB = 16 / SB, NQQ = 32 / QB;
  for (uint i = tid; i < K; i += 256) {
    const uint blk = i / 64, q = i % 64;
    const uint c = ((blk / NQQ) * SB + q / (4 * QB)) * 128 + (blk % NQQ) * 4 * QB + q % (4 * QB);
    uint p = c / 2;
    o[i] = xh[2 * ((p / 64) * 65 + p % 64) + (c & 1)];
  }
// ===== dense_trellis_matmul_prefill_nax
  // Prefill GEMM of one trellis dense tensor (codec DenseCodec<CK>, rows4) of N rows over the chunk's rows: y[t][n0 + r] =
  // scale[r] sum_k W[r][k] x'[t][k], x' = H (signs * x) from dense_trellis_rotate_prefill (row t at x + t XS, columns
  // in the K block order below), f32 accumulation in the NAX MMA, the row scale after it (not bit-identical with
  // dense_trellis_decode_prefill + an fp16 GEMM). The structure of MLX's staged qmm (kPfQ8Gemm): the W tile staged in
  // threadgroup memory (double-buffered), NSG simdgroups of SM = BM / NSG tokens each, x' fragments straight from
  // device memory one block ahead. C8: state t of a segment is the 16-bit window at bit 8 t, a quad of 4 states = one
  // word + 16 bits of the next. K block (64 columns) blk = SB segments x QB quads (SB = min(16, S), QB = 16 / SB, NQQ =
  // 32 / QB; sb = blk / NQQ, qq = blk % NQQ): column sl 4 QB + t of the block = segment sb SB + sl, state qq 4 QB + t.
  // Per block every thread decodes groups of 4 consecutive segments of a row (one 16-byte load per word; fetched before
  // the MMA of the block ahead, decoded and stored after it, like MLX's loader) into Ws [BN][64 + 8]. Output row stride
  // YS (a fused pair's second tensor: y bound at its column offset). Rows of the chunk prm[0]. Grid ((N / BN) * 32 NSG,
  // ceil(rows / BM), 1), threadgroup (32 NSG, 1, 1).
  // Other codecs (CK 1 and 3 .. 7: whole bits per state, B = NB / 128): the states of a block start at bit
  // B 4 QB qq of the segment's stream; the words from there on are fetched (cyclic), shifted down by that bit offset
  // modulo 32, and every quad is read at a compile-time offset (trellis_quad / trellis_quad_w).
  using CC = DenseCodec<CK>;
  constexpr bool IS_C8 = CC::NB == 1024;
  constexpr uint GB_BITS = CC::NB / 128;                         // bits per state (C8: 8)
  constexpr uint NWS = ((4 * (16 / (C / 128 < 16 ? C / 128 : 16)) - 1) * GB_BITS + 16 + 31) / 32;  // words of a block's states
  constexpr uint NWQ = IS_C8 ? 16 / (C / 128 < 16 ? C / 128 : 16) + 1 : NWS + 1;                  // words fetched
  static_assert(IS_C8 || CC::NB % 128 == 0, "whole bits per state");
  constexpr uint S = C / 128, NBLK = C / 64, NTH = 32 * NSG, SB = S < 16 ? S : 16, QB = 16 / SB, NQQ = 32 / QB;
  constexpr uint NGR = BN * SB / 4, UG = (NGR + NTH - 1) / NTH, SL = BN / 16, SM = BM / NSG, TM = SM / 16, LDW = 64 + 8, TS = BN * LDW;
  constexpr uint NW = CC::NW;
  static_assert(!IS_C8 || NW == 32, "the C8 codec (8-bit states)");
  static_assert(S % 4 == 0 && SB * QB == 16 && SL * 16 == BN && SL % 2 == 0 && TM * 16 * NSG == BM &&
                NGR % 32 == 0 && (NGR % NTH == 0 || NGR < NTH), "tile shape");
  threadgroup half Ws[2 * TS];
  const uint n0 = threadgroup_position_in_grid.x * BN;
  const int row0 = int(threadgroup_position_in_grid.y * BM), nr = min(int(BM), prm[0] - row0);
  if (nr <= 0) return;
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  const short2 cc = BaseNAXFrag::get_coord();
  const uint fn = cc.x, fm = cc.y;
  const int sm = int(sg * SM);
  const bool act = sm < nr;                            // this simdgroup has tokens
  // x' (block order) of tokens row0 + sm + m 16 + fm (+ 8), columns fn .. fn + 3 of every fragment (rows past the
  // chunk clamped)
  const device half* xp[TM][2];
  STEEL_PRAGMA_UNROLL
  for (uint m = 0; m < TM; ++m)
    STEEL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      int r = min(sm + int(m * 16 + fm + 8 * i), nr - 1);
      xp[m][i] = x + size_t(row0 + r) * XS + fn;
    }
  half4 ac[4][TM][2], an[4][TM][2];
  auto xload = [&](uint blk) {                         // block blk, fragment f: columns blk 64 + f 16 + fn .. + 3
    const uint base = blk * 64;
    STEEL_PRAGMA_UNROLL
    for (uint f = 0; f < 4; ++f)
      STEEL_PRAGMA_UNROLL
      for (uint m = 0; m < TM; ++m)
        STEEL_PRAGMA_UNROLL
        for (uint i = 0; i < 2; ++i) an[f][m][i] = *((const device half4*)(xp[m][i] + base + 16 * f));
  };
  // decode units: group e = tid + NTH u (u < UG): row e / (SB / 4) of the tile, segments 4 (e % (SB / 4)) .. + 3 of
  // the block's run (one 16-byte load per word index)
  const device uint4* wu[UG];
  STEEL_PRAGMA_UNROLL
  for (uint u = 0; u < UG; ++u) {
    const uint e = min(tid + NTH * u, NGR - 1), row = n0 + e / (SB / 4);
    wu[u] = (const device uint4*)(w + ((row >> 2) * NW * 4 + (row & 3)) * S + 4 * (e % (SB / 4)));
  }
  // C8: words qq QB .. qq QB + QB of block blk (within a segment run the last word carries over); other codecs: the
  // NWQ words from the block's first state on
  uint4 wv[UG][NWQ];
  uint bsh = 0;                                        // other codecs: bit offset of the block's first state in wv[..][0]
  auto wfetch = [&](uint blk) {
    const uint sb = blk / NQQ, qq = blk % NQQ;
    if constexpr (IS_C8) {
      STEEL_PRAGMA_UNROLL
      for (uint u = 0; u < UG; ++u) {
        if (NGR < NTH && tid >= NGR) break;
        if (qq == 0) {
          wv[u][0] = wu[u][sb * SB / 4];
        } else {
          wv[u][0] = wv[u][QB];
        }
        STEEL_PRAGMA_UNROLL
        for (uint j = 1; j <= QB; ++j) {
          const uint wi = (qq * QB + j) % NW;
          wv[u][j] = wu[u][(sb * SB + wi * 4 * S) / 4];
        }
      }
    } else {
      const uint b0 = qq * 4 * QB * GB_BITS, w0 = b0 >> 5;
      STEEL_PRAGMA_UNROLL
      for (uint u = 0; u < UG; ++u) {
        if (NGR < NTH && tid >= NGR) break;
        STEEL_PRAGMA_UNROLL
        for (uint j = 0; j < NWQ; ++j) {
          const uint wi = (w0 + j) % NW;
          wv[u][j] = wu[u][(sb * SB + wi * 4 * S) / 4];
        }
      }
    }
  };
  // the bit offset of the states of block blk in its first fetched word
  auto boff = [&](uint blk) { return ((blk % NQQ) * 4 * QB * GB_BITS) & 31; };
  auto wstore = [&](uint buf) {
    STEEL_PRAGMA_UNROLL
    for (uint u = 0; u < UG; ++u) {
      const uint e = tid + NTH * u;
      if (NGR < NTH && e >= NGR) break;
      threadgroup half* d = Ws + buf * TS + (e / (SB / 4)) * LDW + (e % (SB / 4)) * 16 * QB;
      if constexpr (IS_C8) {
        STEEL_PRAGMA_UNROLL
        for (uint c = 0; c < 4; ++c)
          STEEL_PRAGMA_UNROLL
          for (uint j = 0; j < QB; ++j)
            *((threadgroup half4*)(d + c * 4 * QB + 4 * j)) = trellis_quad<C8C>(wv[u][j][c], wv[u][j + 1][c], 0, 0);
      } else {
        STEEL_PRAGMA_UNROLL
        for (uint c = 0; c < 4; ++c) {
          // the words of segment c shifted down to the block's first state
          uint wd[NWS + 1];
          STEEL_PRAGMA_UNROLL
          for (uint j = 0; j < NWS; ++j) wd[j] = bsh ? (wv[u][j][c] >> bsh) | (wv[u][j + 1][c] << (32 - bsh)) : wv[u][j][c];
          wd[NWS] = 0;
          STEEL_PRAGMA_UNROLL
          for (uint j = 0; j < QB; ++j) {
            constexpr uint B = GB_BITS;
            const uint q = 4 * j * B;                    // compile-time after unrolling
            half4 o;
            if ((q & 31) + 3 * B + 16 <= 64) o = trellis_quad<CC>(wd[q >> 5], wd[(q >> 5) + 1], q & 31, 0);
            else o = trellis_quad_w<CC>(wd, q, 0);
            *((threadgroup half4*)(d + c * 4 * QB + 4 * j)) = o;
          }
        }
      }
    }
  };
  NAXTile<float, TM, SL> Dt;
  Dt.clear();
  wfetch(0);
  bsh = boff(0);
  wstore(0);
  if (act) {
    xload(0);
    STEEL_PRAGMA_UNROLL
    for (uint f = 0; f < 4; ++f)
      STEEL_PRAGMA_UNROLL
      for (uint m = 0; m < TM; ++m) {
        ac[f][m][0] = an[f][m][0];
        ac[f][m][1] = an[f][m][1];
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint blk = 0; blk < NBLK; ++blk) {
    const bool more = blk + 1 < NBLK;
    const uint buf = blk & 1;
    if (more && act) xload(blk + 1);
    if (more) wfetch(blk + 1);
    if (act) {
      const threadgroup half* ws = Ws + buf * TS + fm * LDW + fn;
      STEEL_PRAGMA_UNROLL
      for (uint f = 0; f < 4; ++f) {
        STEEL_PRAGMA_UNROLL
        for (uint j = 0; j < SL; j += 2) {
          const threadgroup half* p0 = ws + (j * 16) * LDW + f * 16;
          const threadgroup half* p1 = p0 + 16 * LDW;
          typename BaseNAXFrag::template dtype_frag_t<half> b0, b1;
          STEEL_PRAGMA_UNROLL
          for (uint h = 0; h < 2; ++h) {
            const half4 u0 = *((const threadgroup half4*)(p0 + h * 8 * LDW));
            const half4 u1 = *((const threadgroup half4*)(p1 + h * 8 * LDW));
            STEEL_PRAGMA_UNROLL
            for (uint c = 0; c < 4; ++c) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (uint m = 0; m < TM; ++m) {
            typename BaseNAXFrag::template dtype_frag_t<half> a;
            STEEL_PRAGMA_UNROLL
            for (uint c = 0; c < 4; ++c) {
              a[c] = ac[f][m][0][c];
              a[4 + c] = ac[f][m][1][c];
            }
            BaseNAXFrag::mma(Dt.frag_at(m, j), Dt.frag_at(m, j + 1), a, metal::bool_constant<false>{}, b0, b1,
                             metal::bool_constant<true>{});
          }
        }
      }
    }
    if (more && act)
      STEEL_PRAGMA_UNROLL
      for (uint f = 0; f < 4; ++f)
        STEEL_PRAGMA_UNROLL
        for (uint m = 0; m < TM; ++m) {
          ac[f][m][0] = an[f][m][0];
          ac[f][m][1] = an[f][m][1];
        }
    if (more) {
      bsh = boff(blk + 1);
      wstore((blk + 1) & 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!act) return;
  // epilogue: D [tokens][rows] * row scale -> y (4 consecutive outputs per lane and fragment row)
  STEEL_PRAGMA_UNROLL
  for (uint j = 0; j < SL; ++j) {
    const float4 scl = *((const device float4*)(sc + n0 + j * 16 + fn));
    STEEL_PRAGMA_UNROLL
    for (uint m = 0; m < TM; ++m) {
      auto fr = Dt.frag_at(m, j);
      STEEL_PRAGMA_UNROLL
      for (uint i = 0; i < 2; ++i) {
        const int t = sm + int(m * 16 + fm + 8 * i);
        if (t < nr) {
          half4 o = half4(fr[i * 4] * scl[0], fr[i * 4 + 1] * scl[1], fr[i * 4 + 2] * scl[2], fr[i * 4 + 3] * scl[3]);
          *((device half4*)(y + size_t(row0 + t) * YS + n0 + j * 16 + fn)) = o;
        }
      }
    }
  }
// ===== dense_matmul_staged_prefill_nax
  // y[M, N] = x[M, K] W^T with fp16 W [N, K] (the unquantized projections: in_proj_ba, kv_proj, indexer qk_proj,
  // router (+ shared_expert_gate row)): kPfQ8Gemm's staged NAX structure with a plain fp16 weight loader. N % 64 == 0
  // (pad the weight rows), K % 64 == 0. prm int [1] = M. Grid / threadgroup as kPfQ8Gemm.
  threadgroup half Ws[2 * 64 * (64 + 8)];
  pf_mm_t_nax_staged<K, N, BM, 64, 64, BM / WM, false>(w, (const device half*)w, (const device half*)w, x, y, Ws, prm[0],
                                                        threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                                                        thread_index_in_simdgroup);

// ===== dense_matmul_prefill_nax
  // y[M, N] = x[M, K] W^T, fp16, float sums: one matmul2d tile of 64 rows x 32 columns per simdgroup, both operands
  // straight from device memory, K in blocks of 64 (M5: 17 to 23 % faster than the staged
  // dense_matmul_staged_prefill_nax for 2,048 rows). K and N multiples of 128, rows rounded up to 64 (x and y must have
  // them). Grid (N / 128 * 128, ceil(M / 64), 1), threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 64, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 64), S{1, K}), b((device half*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 64>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, 64>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      o[size_t(q[1]) * N + q[0]] = half(c[i]);
    }

// ===== dense_matmul_int8_prefill_nax
  // y[M, N] = (xq[M, K] wq[N, K]^T) * xs[row] * ws[column]: INT8 x INT8 on the matrix units with exact INT32 sums, the row
  // scale of the activations and the column scale of the weights applied to the sum, fp16 out (the image tower of the OCR
  // model; its inputs come from vision_rotate_quant). Tiles and grid as dense_matmul_prefill_nax: K and N multiples of 128,
  // rows rounded up to 64 (xq, xs and y must have them). Grid (N / 128 * 128, ceil(M / 64), 1), threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device int8_t, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 64, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device int8_t*)x + size_t(mo) * K, E(K, 64), S{1, K}), b((device int8_t*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 64>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, int32_t>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, 64>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      o[size_t(q[1]) * N + q[0]] = half(float(c[i]) * xs[mo + q[1]] * ws[no + q[0]]);
    }

// ===== dense_matmul_down_prefill_nax
  // A hyper-connection's down projection with hyper_act_prefill: a = silu(y / 4) (fp16 steps). Grid and threadgroup as
  // dense_matmul_prefill_nax.
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 64, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 64), S{1, K}), b((device half*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      64, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 64>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, float>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, 64>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      const half v = half(c[i]) * half(0.25);
      o[size_t(q[1]) * N + q[0]] = v * q4_sigmoid(v);
    }

// ===== dense_matmul_mix_prefill_nax
  // A hyper-connection's up projection with hyper_mix_prefill: a simdgroup computes 32 columns of 32 rows for the four
  // streams (rows s 2048 + c of the up weights) and mixes them, so the [M, 8192] product is never written: mixed = mean
  // over s of sigmoid(up) hn, fp16 steps in stream order; INJ: the inject factors from bi. K 256. Grid (2048 / 32 * 32,
  // ceil(M / 32), 1), threadgroup (128, 1, 1).
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device half, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * 32, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device half*)x + size_t(mo) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, 32>(0, 0));
  half mix[40];
  STEEL_PRAGMA_UNROLL
  for (int r = 0; r < 4; r++) {
    Tn b((device half*)w + size_t(r * M_H + no) * K, E(K, 32), S{1, K});
    using B = decltype(b.template slice<64, 32>(0, 0));
    auto c = op.template get_destination_cooperative_tensor<A, B, float>();
    for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
    for (int k = 0; k < K; k += 64) {
      auto s = a.template slice<64, 32>(k, 0);
      auto t = b.template slice<64, 32>(k, 0);
      op.run(s, t, c);
    }
    for (uint16_t i = 0; i < c.get_capacity(); i++)
      if (c.is_valid_element(i)) {
        auto q = c.get_multidimensional_index(i);
        const half p = q4_sigmoid(half(c[i])) * hn[size_t(mo + q[1]) * M_HC + r * M_H + no + q[0]];
        mix[i] = r == 0 ? p + half(0) : p + mix[i];
        if (r == 3) y[size_t(mo + q[1]) * M_H + no + q[0]] = mix[i] * half(0.25);
      }
  }
  if (INJ && no == 0)
    for (uint j = thread_index_in_simdgroup; j < 128; j += 32) inj[size_t(mo) * 4 + j] = half(2) * q4_sigmoid(bi[size_t(mo) * 4 + j] * half(0.25));
// ===== dense_matmul_thin_prefill_nax
  // MLX gemm_thin_nax (steel/gemm/kernels/steel_gemm_thin_nax.h, 0.32.5) for y[M, N] = x[M, K] W^T with fp16 W [N, K]
  // (transpose_b, UM = UN = 2, SM = 1, no out source), the matmul MLX runs for N <= 64 or M <= 64 (in_proj_ba,
  // block_inject, and every fp16 projection of a chunk of <= 64 rows). SN = 1, KS = 4 for M < 2048, else SN = 2, KS = 2.
  // align_M / align_N / align_K as MLX's function constants. prm int [1] = M. Grid (ceil(M / 32) ceil(N / (32 SN))
  // * 32 SN KS, 1, 1), threadgroup (32 SN KS, 1, 1).
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device half, extents_t, metal::tensor_inline>;
  constexpr int UM = 2, UN = 2, SM = 1;
  constexpr int TSM = 16 * UM;
  constexpr int TSN = 16 * UN;
  constexpr int BK = 64;
  const int M = prm[0];
  constexpr int lda = K, ldb = K, ldd = N;
  const bool align_M = M % 32 == 0;
  constexpr bool align_N = N % (32 * SN) == 0;
  constexpr bool align_K = K % 64 == 0;
  const int tiles_m = (M + 31) / 32;
  const int k_iters = ((K + 63) / 64 + KS - 1) / KS;
  const device half* A = x;
  const device half* B = w;
  device half* D = y;
  const int tgp = threadgroup_position_in_grid.x;
  const int tile_m = tgp % tiles_m;
  const int tile_n = tgp / tiles_m;
  const int k_group = simdgroup_index_in_threadgroup / (SM * SN);
  const int sg = simdgroup_index_in_threadgroup % (SM * SN);
  int m_off = (tile_m * SM + sg % SM) * TSM;
  int n_off = (tile_n * SN + sg / SM) * TSN;
  const bool active = (align_M || m_off < M) && (align_N || n_off < N);
  if (!align_M && m_off + TSM > M && M >= TSM) m_off = M - TSM;
  if (!align_N && n_off + TSN > N && N >= TSN) n_off = N - TSN;
  const bool inside = (align_M || m_off + TSM <= M) && (align_N || n_off + TSN <= N);
  const int rows = active ? M - m_off : 0;
  const int cols = active ? N - n_off : 0;
  A += int64_t(m_off) * lda;
  B += int64_t(n_off) * ldb;
  D += int64_t(m_off) * ldd + n_off;
  tensor_t tA((device half*)A, extents_t(K, rows), strides_t{1, lda});
  tensor_t tB((device half*)B, extents_t(K, cols), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  auto b_tail = [&](int k) { return tB.template slice<metal::dynamic_extent, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<half, half, float>();
  for (int it = 0; it < k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (!active || k >= K) continue;
    if (inside && (align_K || k + BK <= K)) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else if (inside) {
      auto a = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
      auto b = b_tail(k);
      op.run(a, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      tensor_t vA((device half*)A + k, extents_t(kk, rows), strides_t{1, lda});
      tensor_t vB((device half*)B + int64_t(k), extents_t(kk, cols), strides_t{1, ldb});
      op.run(vA, vB, Dacc);
    }
  }
  if constexpr (KS > 1) {
    using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    threadgroup float partials[(KS - 1) * SM * SN * kBlockSize];
    if (active && k_group > 0) {
      tg_tensor_t tP(partials + ((k_group - 1) * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && k_group == 0) {
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(partials + (g * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        STEEL_PRAGMA_UNROLL
        for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
      }
    }
  }
  if (k_group != 0 || !active) return;
  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, half>();
  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = static_cast<half>(Dacc[i]);
  tensor_t tD(D, extents_t(cols, rows), strides_t{1, ldd});
  if (inside) {
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
  } else {
    Dout.store(tD);
  }

