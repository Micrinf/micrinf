// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: steel/attn/kernels/steel_attention_nax.h (attention_nax_dsplit), rms_norm.metal, rope.metal)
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
// Prefill full attention (reference Model::attention for S > 1 rows): kPfAttnPrep (q/k norm + RoPE + KV / indexer-key
// append) and kPfAttn (causal or masked SDPA on the NAX tiles, MLX steel attention_nax_dsplit, + output gate).
// MLX-style bodies wrapped by src/prefill/kernels.rs.
//
// ===== kPfAttnPrep
  // S rows at positions off + t (off = prm[1]), one threadgroup of HD / 4 threads per (head, token):
  //   heads 0..NH-1:   q = rms(qg[t, h, :HD], q_norm) (Qwen4 (1 + w)), RoPE (first RD dims, non-traditional, base
  //                    2^rb[0]) -> q [S, NH, HD]
  //   heads NH..:      k = rms(kv[t, j HD ...], k_norm), RoPE -> kc[j][off + t]; v -> vc[j][off + t]; the first also
  //                    copies the indexer key qk[t, IH ID ...] -> ik[off + t]
  // Same arithmetic as the decode kAttnPrep (kernels/attn.metal: MLX rms_single_row, MLX rope at offset off).
  // qg half [S, NH, 2 HD] (q | gate), kv half [S, 2 NKV HD], qk half [S, (IH + 1) ID], prm int [2] = {S, off}.
  // Grid (HD / 4 * (NH + NKV), S, 1), threadgroup (HD / 4, 1, 1). Caches [NKV][CAP][HD] (KQ > 0: INT8 rows,
  // quantized as the decode kAttnPrep), ik [8192][ID]: a ring indexed by position mod 8192 (only the newest groups'
  // raw keys are ever read back: kPfIdxGroupKeys / kIdxGroupKey).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x, t = threadgroup_position_in_grid.y;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = prm[1] + int(t);
  const int prow = kv_row<LP>(pt, pos);  // physical row (paged KV)
  bool isq = hh < NH;
  uint j = isq ? 0 : hh - NH;
  const device half* xr = isq ? qg + (size_t(t) * NH + hh) * 2 * HD : kv + size_t(t) * 2 * NKV * HD + j * HD;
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
  device half* dst = isq ? q + (size_t(t) * NH + hh) * HD : kc + (size_t(j) * CAP + prow) * HD;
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
    const device half* vs = kv + size_t(t) * 2 * NKV * HD + NKV * HD + j * HD;
    if constexpr (KQ == 0) {
      device half* vd = vc + (size_t(j) * CAP + prow) * HD;
      for (uint d = lid; d < HD; d += TG) vd[d] = vs[d];
    } else {
      static_assert(TG * 4 == HD, "4 values per thread");
      constexpr int ROW = q4_kv_row<HD, KQ>();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const size_t r = (size_t(j) * CAP + prow) * ROW;
      q4_kv8_put4<HD, KQ>((device char*)kc + r, lid, half4(k8[4 * lid], k8[4 * lid + 1], k8[4 * lid + 2], k8[4 * lid + 3]));
      q4_kv8_put4<HD, KQ>((device char*)vc + r, lid, *(const device half4*)(vs + 4 * lid));
    }
    if (j == 0) {
      const device half* is = qk + size_t(t) * (IH + 1) * ID + IH * ID;
      for (uint d = lid; d < ID; d += TG) ik[(size_t(pos) & 8191) * ID + d] = is[d];  // ring of 8192 rows (kv::IK_RING)
    }
  }

// ===== kPfAttn
  // Prefill SDPA + output gate. MLX attention_nax_dsplit (steel_attention_nax.h, 0.32.5: the NAX kernel MLX uses for
  // head dim 256; WN simdgroups split the head dim and exchange partial Q K^T scores through threadgroup memory)
  // with the strides of this engine's buffers, no window / sinks / LSE, then o = fp16(attn) * sigmoid(gate) (fp16
  // MLX ops) written to og [S, NH * D].
  //   q half [S, NH, D] (after norm + RoPE), kc / vc half [NKV][CAP][D] (rows 0 .. kL - 1 valid), qg half
  //   [S, NH, 2 D] (gate = second half), mask uint8 [S][MS] (MASK only: nonzero = attend; QSA selection), prm int
  //   [4] = {qL = S, kL = off + S, qL_off = off, MS}, sc float [1] = attention scale.
  // CAUSAL: query row r (absolute off + r) attends keys c <= off + r. Template BQ = 16 WM, BK, WM, WN. KQ > 0: INT8
  // cache rows, each K / V fragment dequantized to its fp16 values on load (the tiles equal those of the fp16 cache).
  // Grid (ceil(S / BQ) * WM * WN * 32, NH, 1), threadgroup (WM * WN * 32, 1, 1).
  using AccumType = float;
  const int qL = prm[0], kL = prm[1], qL_off = prm[2];
  const int NKb = (kL + BK - 1) / BK, NK_aligned = kL / BK, kL_rem = kL - NK_aligned * BK;
  const int NQ_aligned = qL / BQ, qL_rem = qL - NQ_aligned * BQ;
  const bool align_Q = qL_rem == 0, align_K = kL_rem == 0;
  const uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  constexpr int QS = NH * D;                     // q / o row stride
  const device half* Q = q + size_t(tid.x) * BQ * QS + tid.y * D;
  const int kv_head_idx = int(tid.y) / (NH / NKV);
  const device half* K = kc + size_t(kv_head_idx) * CAP * D;
  const device half* V = vc + size_t(kv_head_idx) * CAP * D;
  device half* O = og + size_t(tid.x) * BQ * QS + tid.y * D;
  const device half* G = qg + size_t(tid.x) * BQ * (2 * QS) + tid.y * 2 * D + D;
  auto Mk = mask;  // device (or constant when MLX passes a 1-element dummy)
  constexpr int KQ8 = KQ == 0 ? 32 : KQ;
  constexpr int ROW8 = q4_kv_row<D, KQ8>();
  const device char* K8 = (const device char*)kc + size_t(kv_head_idx) * CAP * ROW8;
  const device char* V8 = (const device char*)vc + size_t(kv_head_idx) * CAP * ROW8;
  // one 16 x 16 fragment at rows r0.., columns c0.. of an INT8 cache (as NAXFrag load_rows: rows >= kL are 0)
  // (paged KV: a fragment's 16 rows start at a multiple of 16, so they lie in one page of >= 16 rows: one lookup)
  static_assert(LP == 0 || LP >= 4, "pages of at least 16 rows");
  auto frag8 = [&](thread metal::vec<half, 8>& f, const device char* rows, int r0, int c0) {
    const short2 fc = BaseNAXFrag::get_coord();
    const int p0 = kv_row<LP>(pt, r0);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
      const int r = r0 + fc.y + i * 8;
      if (r < kL) {
        const device char* rp = rows + size_t(p0 + fc.y + i * 8) * ROW8;
        const int c = c0 + fc.x;
        const char4 qv = *(const device char4*)(rp + c);
        const half sv = ((const device half*)(rp + D))[c / KQ8];
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) f[i * 4 + j] = q4_kv_deq(qv[j], sv);
      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) f[i * 4 + j] = half(0);
      }
    }
  };
  // the same for an fp16 cache with paged rows (LP > 0: consecutive positions are not consecutive rows)
  const device half* K0 = kc + size_t(kv_head_idx) * CAP * D;
  const device half* V0 = vc + size_t(kv_head_idx) * CAP * D;
  auto frag16 = [&](thread metal::vec<half, 8>& f, const device half* rows, int r0, int c0) {
    const short2 fc = BaseNAXFrag::get_coord();
    const int p0 = kv_row<LP>(pt, r0);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
      const int r = r0 + fc.y + i * 8;
      if (r < kL) {
        const half4 v = *(const device half4*)(rows + size_t(p0 + fc.y + i * 8) * D + c0 + fc.x);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) f[i * 4 + j] = v[j];
      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) f[i * 4 + j] = half(0);
      }
    }
  };

  const metal::uniform<float> scale2 = make_uniform(sc[0]) * make_uniform(1.44269504089f);
  constexpr short kU = 16;
  static_assert(WN == 2 || WN == 4, "The head-dim split kernel needs WN == 2 or WN == 4");
  constexpr int kNWarps = WM;
  static_assert(BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0, "Each simdgroup must host 1 matrix along Q");
  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = D / kU;
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "Check TQ");
  static_assert(TD % WN == 0, "The head dim must split evenly across WN");
  constexpr int TDh = TD / WN;
  constexpr int BDh = D / WN;
  static_assert(TDh % 2 == 0 && TK % 2 == 0, "pairs");
  const short row_group = simd_group_id / WN;
  const short d_group = simd_group_id % WN;
  using otile_t = NAXTile<AccumType, TQ, TDh>;
  otile_t Otile;
  Otile.clear();
  const short tm = kU * TQ * row_group;
  Q += tm * QS + d_group * BDh;
  K += d_group * BDh;
  V += d_group * BDh;
  O += tm * QS + d_group * BDh;
  G += tm * (2 * QS) + d_group * BDh;
  constexpr short kRowsPT = otile_t::kRowsPerThread;
  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};
  constexpr AccumType neg_inf = -3.40282346638528859811704183484516925e+38f;  // MLX Limits<float>::finite_min
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) max_score[i] = neg_inf;

  int kb_lim = NKb;
  int kb_min_causal = NKb;
  const int q_max = (tid.x + 1) * BQ + qL_off;
  const int q_min = max(0, int(tid.x) * BQ + qL_off);
  if (CAUSAL) {
    kb_lim = min(NKb, (q_max + BK - 1) / BK);
    kb_min_causal = q_min / BK;
  } else if (MASK) {
    // The QSA mask never selects keys past the query position, so key blocks past the last query row are fully
    // masked: skipping them leaves every bit of the result unchanged (their exp2 weights are 0 after the rescale).
    kb_lim = min(NKb, (q_max + BK - 1) / BK);
  }
  const bool is_last_q = int(tid.x) == NQ_aligned;
  const short lim_rows_q = qL_rem - tm;
  const short lim_rows_k = kL_rem;
  using stile_t = NAXTile<AccumType, TQ, TK>;
  constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
  threadgroup AccumType s_xchg[WM][WN][TK * kEPF * 32];
  NAXTile<half, 1, 1> Qtiles[TDh];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; id++) {
    if (!align_Q && is_last_q) Qtiles[id].load_rows(Q + id * kU, QS, lim_rows_q);
    else Qtiles[id].load(Q + id * kU, QS);
  }
  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  for (int kb = 0; kb < kb_lim; kb++) {
    const int is_last_k = (kb == NK_aligned);
    stile_t Stile;
    Stile.clear();
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<half, 2, 1> Ktile;
        if constexpr (KQ != 0) {
          const int r0 = kb * BK + ik * kU, c0 = d_group * BDh + id * kU;
          frag8(Ktile.frag_at(0, 0), K8, r0, c0);
          frag8(Ktile.frag_at(1, 0), K8, r0 + 16, c0);
        } else if constexpr (LP != 0) {
          const int r0 = kb * BK + ik * kU, c0 = d_group * BDh + id * kU;
          frag16(Ktile.frag_at(0, 0), K0, r0, c0);
          frag16(Ktile.frag_at(1, 0), K0, r0 + 16, c0);
        } else {
        const int K_load_off = ik * kU * D + id * kU;
        if (!align_K && is_last_k) Ktile.load_rows(K + K_load_off, D, lim_rows_k - ik * kU);
        else Ktile.load(K + K_load_off, D);
        }
        stile_t::NAXFrag_t::mma(Stile.frag_at(0, ik), Stile.frag_at(0, ik + 1), Qtiles[id].frag_at(0, 0),
                                metal::false_type{}, Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
      }
    }
    threadgroup AccumType* slot = s_xchg[row_group][d_group];
    const short base = short(simd_lane_id) * (TK * kEPF);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) slot[base + ik * kEPF + i] = s[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) s[i] = s_xchg[row_group][0][base + ik * kEPF + i];
      STEEL_PRAGMA_UNROLL
      for (short peer_group = 1; peer_group < WN; peer_group++) {
        const threadgroup AccumType* peer = s_xchg[row_group][peer_group];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) s[i] += peer[base + ik * kEPF + i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= float(scale2);
    if (!align_K && is_last_k) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : neg_inf;
          }
        }
      }
    }
    if (CAUSAL && kb >= kb_min_causal) {
      const int base_row = tid.x * BQ + qL_off + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto r = base_row + ii * stile_t::kFragRowsJump + sm;
            const auto c = base_col + ik * kU + jj + sn;
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = (r < c) ? neg_inf : fg[loc];
          }
        }
      }
    }
    if (MASK) {
      // MLX has_mask with a bool mask: fragment loads guarded by (qL, kL) at the edges
      const int base_row = tid.x * BQ + tm;
      const int base_col = kb * BK;
      const int MS = prm[3];
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const int r = base_row + ii * stile_t::kFragRowsJump + sm;
            const int c = base_col + ik * kU + jj + sn;
            const auto loc = ii * stile_t::kFragThrCols + jj;
            bool m = (r < qL && c < kL) ? (Mk[size_t(r) * MS + c] != 0) : false;
            fg[loc] = m ? fg[loc] : neg_inf;
          }
        }
      }
    }
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
    Stile.template row_reduce<PfMaxOp>(new_max);
    Stile.template row_bin_op<PfExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) sum_score[i] = sum_score[i] * factor[i];
    Stile.template row_reduce<PfSumOp>(sum_score);
    Otile.template row_bin_op<PfMulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<half, 1, 2> Vtile;
        if constexpr (KQ != 0) {
          const int r0 = kb * BK + ik * kU, c0 = d_group * BDh + id * kU;
          frag8(Vtile.frag_at(0, 0), V8, r0, c0);
          frag8(Vtile.frag_at(0, 1), V8, r0, c0 + 16);
        } else if constexpr (LP != 0) {
          const int r0 = kb * BK + ik * kU, c0 = d_group * BDh + id * kU;
          frag16(Vtile.frag_at(0, 0), V0, r0, c0);
          frag16(Vtile.frag_at(0, 1), V0, r0, c0 + 16);
        } else {
        const int V_load_off = ik * kU * D + id * kU;
        if (!align_K && is_last_k) Vtile.load_rows(V + V_load_off, D, lim_rows_k - ik * kU);
        else Vtile.load(V + V_load_off, D);
        }
        otile_t::NAXFrag_t::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik),
                                metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
      }
    }
    K += BK * D;
    V += BK * D;
  }
  threadgroup_barrier(mem_flags::mem_none);
  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.f / sum_score[i];
  Otile.template row_bin_op<PfMulOp>(rcp);
  // epilogue: o = fp16(attn) * sigmoid(gate), rows < lim_rows_q on the last partial block
  const int rows = (!align_Q && is_last_q) ? int(lim_rows_q) : kU;
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; id++) {
    thread auto& fr = Otile.frag_at(0, id);
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < otile_t::kElemsPerFrag; e++) {
      const short2 cc = otile_t::NAXFrag_t::get_coord(e);
      if (cc.y < rows) {
        half o = half(fr[e]);
        half g = G[cc.y * (2 * QS) + id * kU + cc.x];
        O[cc.y * QS + id * kU + cc.x] = o * pf_sigmoid(g);
      }
    }
  }

// ===== kPfIdxQ
  // Indexer queries of S rows (reference Model::indexer): head h of row t = rms(qk[t, h ID ...], q_layernorm) (Qwen4
  // (1 + w)), MLX rope at pos = off + t (off = prm[1]; rope_single as kPfAttnPrep, rb[0] = log2(theta)) -> iq
  // [S, IH, ID]. qk half [S, (IH + 1) ID]. Grid (32, IH, S), threadgroup (32, 1, 1) (ID = 128: 4 values per lane).
  constexpr int NR = 4;
  static_assert(ID == 128, "4 values per lane");
  threadgroup half normed[ID];
  uint lid = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.y, t = threadgroup_position_in_grid.z;
  const int pos = prm[1] + int(t);
  const device half* xr = qk + size_t(t) * (IH + 1) * ID + h * ID;
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    thread_x[i] = xr[lid * NR + i];
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / ID + 1e-6f);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * inv;
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(qw[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < ID; d += 32) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float fd = static_cast<float>(dd) / static_cast<float>(HALF);
      float inv_freq = metal::precise::exp2(-fd * rb[0]);
      float theta = (1.0f * static_cast<float>(pos)) * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(normed[dd]);
      float x2 = static_cast<float>(normed[dd + HALF]);
      float r = d < HALF ? x1 * costheta - x2 * sintheta : x1 * sintheta + x2 * costheta;
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    iq[(size_t(t) * IH + h) * ID + d] = o;
  }

// ===== kPfIdxGroupKeys
  // Indexer group keys of groups g0 = prm[0] .. g1 = prm[1] (reference Model::indexer, every group independent): mean of
  // the 4 fp16 raw keys ik[4g .. 4g + 3] in float32, fp16, rms(k_layernorm), MLX-op rope_at (float32 inv = 1 /
  // pow(theta, 2i / RD), f = 4 g inv, precise cos / sin) at 4 g, fp16 -> kg[g]. th[0] = theta. Same arithmetic as the
  // decode engine's kIdxGroupKey. Grid (ceil((g1 - g0) / 8) * 256, 1, 1), threadgroup (256, 1, 1).
  constexpr int ID = 128, NR = 4, HALF = RD / 2;
  threadgroup half normed[8][ID];
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int g = prm[0] + int(threadgroup_position_in_grid.x) * 8 + int(sg);
  if (g >= prm[1]) return;
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    uint d = lane * NR + i;
    float t = 0;
    for (int r = 0; r < 4; r++) t = float(ik[(size_t(g * 4 + r) & 8191) * ID + d]) + t;  // ring (kv::IK_RING)
    float m = t * 0.25f;
    thread_x[i] = float(half(m));
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / ID + 1e-6f);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * inv;
    normed[sg][lane * NR + i] = static_cast<half>(n * (1.0f + float(kw[lane * NR + i])));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = lane; d < uint(ID); d += 32) {
    half o;
    if (d < uint(RD)) {
      uint dd = d < uint(HALF) ? d : d - HALF;
      float e = float(2 * dd) / float(RD);
      float pw = metal::precise::pow(th[0], e);
      float invf = 1.0f / pw;
      float f = float(g * 4) * invf;
      float cs = metal::precise::cos(f), sn = metal::precise::sin(f);
      float x1 = float(normed[sg][dd]), x2 = float(normed[sg][dd + HALF]);
      float r;
      if (d < uint(HALF)) {
        float p1 = x1 * cs;
        float p2 = x2 * sn;
        r = p1 - p2;
      } else {
        float p1 = x2 * cs;
        float p2 = x1 * sn;
        r = p1 + p2;
      }
      o = static_cast<half>(r);
    } else {
      o = normed[sg][d];
    }
    kg[size_t(kv_grp<LP>(pt, g)) * ID + d] = o;
  }

