// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Long-context prefill kernels (src/longctx/mod.rs): S query rows at positions off .. off + S - 1, each with its own
// top-512 indexer groups, attended with exactly the tokens of its selection.
// lp layout (int32 [16], longctx::Params): lp[0] T, lp[1] ng = complete groups at the end of the chunk, lp[2] cap,
// lp[8] S, lp[9] off, lp[10] wstride, lp[11] ustride, lp[12] sstride.
//
// Pipeline per chunk and layer (one pass per kernel, every stage separated by a barrier):
//   kLcPfScoreNax   sc[S][ng] = sum_h relu(q_h . kg) / sqrt(128)       (NAX tiles, half in / float accumulate)
//   kLcPfSelect     (LIST) per row: its top-512 groups as an ascending list            (one threadgroup per row)
//   kLcPfGatherAttn per (query row, kv head): attention over the 4 tokens of every selected group + the tail window,
//                   output gate in the epilogue.
// ===== kLcPfScoreNax
  // As kLcPfScore on the M5 neural accelerators (MLX steel NAX tiles, the kGroupedNax structure of kernels/trellis.metal):
  // C [S * 4 rows (query s, head h) x ng] = IQ [S * 4 x 128] KG^T, threadgroup tile 64 rows (16 queries) x 128 groups,
  // 8 simdgroups of 32 x 32 (NAXTile<float, 2, 2>), K in 2 blocks of 64 staged in threadgroup memory (fp16, row pitch
  // 72). Epilogue fused: relu, sum of the 4 head rows of each query (lanes xor 2 / 4 / 6, MLX order ((h0 + h1) + h2) + h3), / sqrt(128),
  // float32 store sc[s][g]. Library header: kNaxHeader. S a multiple of 16.
  // Grid (ceil(ng / 128) * 256, S / 16, 1), threadgroup (256, 1, 1).
  constexpr uint ID = 128, BM = 64, BN = 128, BK = 64, LD = BK + 8, SGN = 4;
  threadgroup half xs[BM * LD];
  threadgroup half ws[BN * LD];
  const int S = lp[8], ng = lp[1];
  const uint m0 = threadgroup_position_in_grid.y * BM, n0 = threadgroup_position_in_grid.x * BN;
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const uint sm = sg / SGN, sn = sg % SGN;
  NAXTile<float, 2, 2> Ct;
  Ct.clear();
  for (uint kblk = 0; kblk < ID / BK; ++kblk) {
    for (uint i = tid; i < BM * BK / 4; i += 256) {
      uint r = i / (BK / 4), c4 = i % (BK / 4);
      half4 v = int(m0 + r) < S * 4 ? ((const device half4*)(iq + size_t(m0 + r) * ID + kblk * BK))[c4] : half4(0.0h);
      *((threadgroup half4*)(xs + r * LD + c4 * 4)) = v;
    }
    for (uint i = tid; i < BN * BK / 4; i += 256) {
      uint r = i / (BK / 4), c4 = i % (BK / 4);
      half4 v = int(n0 + r) < ng ? ((const device half4*)(kg + size_t(kv_grp<LP>(pt, int(n0 + r))) * ID + kblk * BK))[c4] : half4(0.0h);
      *((threadgroup half4*)(ws + r * LD + c4 * 4)) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 16) {
      NAXTile<half, 2, 1> At;
      NAXTile<half, 1, 2> Bt;
      At.template load<half, LD, 1>(xs + (sm * 32) * LD + kk);
      Bt.template load<half, 1, LD>(ws + (sn * 32) * LD + kk);
      tile_matmad_nax(Ct, At, metal::bool_constant<false>{}, Bt, metal::bool_constant<false>{});
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool writer = ((lane >> 1) & 3) == 0;
  for (short i = 0; i < 2; ++i)
    for (short j = 0; j < 2; ++j) {
      auto fr = Ct.frag_at(i, j);
      for (short e = 0; e < decltype(Ct)::kElemsPerFrag; ++e) {
        // head sum in MLX's order (sum over the head axis = col_reduce_small: ((h0 + h1) + h2) + h3)
        float v = metal::max(fr[e], 0.0f);
        const float v1 = simd_shuffle_xor(v, ushort(2)), v2 = simd_shuffle_xor(v, ushort(4)), v3 = simd_shuffle_xor(v, ushort(6));
        v = ((v + v1) + v2) + v3;
        short2 cc = BaseNAXFrag::get_coord(e);
        int r = int(m0 + sm * 32 + i * 16 + cc.y);
        int g = int(n0 + sn * 32 + j * 16 + cc.x);
        if (writer && g < ng && r < S * 4) sc[size_t(r >> 2) * lp[12] + g] = v / 11.313708498984761f;
      }
    }
// ===== kLcPfSelect
  // Per query row s (one threadgroup each): its nv = floor((off + s + 1) / 4) complete groups are the candidates; nv
  // <= KG: all of them, else the top KG by score (ties: lower group index), as the decode top-k. Scores sc[s][g], row
  // stride lp[12]. Output: LIST = false: every selected group g sets bit s % BQ of words[s / BQ][g] (row stride
  // wstride = lp[10]; words zero on entry, kLcPfUnion clears them), for kLcPfAttn; LIST = true: the row's groups in
  // ascending order rsel[s][0 .. min(nv, KG)) (for kLcPfGatherAttn; replaces the S x T byte mask of kPfIdxMask):
  // the KG selected groups are collected in threadgroup memory and sorted (bitonic), so any ng works (MAXG is
  // unused: kept as a template parameter for the host's instance names).
  // Grid (S * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr int NT = 1024, CAPC = 1024;  // 16 KB histogram + 8 KB candidates + 2 KB selection (KG = 512)
  static_assert((KG & (KG - 1)) == 0 && KG <= 2 * NT, "KG: a power of two <= 2 NT");
  threadgroup atomic_uint th[LC_NB];
  threadgroup ulong cand[CAPC];
  threadgroup int lsel[LIST ? KG : 1];
  threadgroup atomic_uint lcnt[1];
  threadgroup uint scratch[32];
  threadgroup uint res[4];
  threadgroup atomic_uint cnt[1];
  const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int s = threadgroup_position_in_grid.x;
  const int ng = lp[1], off = lp[9], wstride = lp[10];
  const int nv = min(ng, (off + s + 1) >> 2);
  device atomic_uint* wrow = (device atomic_uint*)words + size_t(s / BQ) * wstride;
  device int* lrow = rsel + size_t(s) * KG;
  const uint bit = 1u << (s % BQ);
  auto emit = [&](int g) {
    if (LIST) {
      uint p = atomic_fetch_add_explicit(&lcnt[0], 1u, memory_order_relaxed);
      if (p < uint(KG)) lsel[p] = g;
    } else {
      atomic_fetch_or_explicit(&wrow[g], bit, memory_order_relaxed);
    }
  };
  if (nv <= KG) {
    for (int g = tid; g < nv; g += NT) {
      if (LIST) lrow[g] = g;
      else emit(g);
    }
    return;
  }
  const device float* row = sc + size_t(s) * lp[12];
  for (uint i = tid; i < uint(LC_NB); i += NT) atomic_store_explicit(&th[i], 0u, memory_order_relaxed);
  if (LIST) {
    for (uint i = tid; i < uint(KG); i += NT) lsel[i] = 0x7fffffff;
    if (tid == 0) atomic_store_explicit(&lcnt[0], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < nv; i += NT) atomic_fetch_add_explicit(&th[lc_key(row[i]) >> LC_HSHIFT], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto hl = [&](int b) -> uint { return atomic_load_explicit(&th[b], memory_order_relaxed); };
  lc_find_bin<NT, LC_NB>(hl, uint(KG), scratch, res, tid, sg, lane);
  const uint bs = res[0], above = res[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto scf = [&](int i) -> float { return row[i]; };
  lc_select_rest<NT, CAPC>(scf, nv, uint(KG), bs, above, emit, cand, cnt, scratch, res, tid, sg, lane);
  if (!LIST) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // ascending group order (the selection emits exactly KG distinct groups)
  for (uint k = 2; k <= uint(KG); k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      for (uint i = tid; i < uint(KG); i += NT) {
        uint p = i ^ j;
        if (p > i) {
          int x = lsel[i], y = lsel[p];
          if (((i & k) == 0) ? (x > y) : (x < y)) { lsel[i] = y; lsel[p] = x; }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint i = tid; i < uint(KG); i += NT) lrow[i] = lsel[i];
// ===== kLcPfGatherAttn
  // Sparse prefill attention, per-query gather (the prefill module's proposal, src/prefill/mod.rs): threadgroup (s, kvh)
  // computes query row s (position p = off + s) for the 8 q heads of kv head kvh over exactly its own tokens: the
  // 4 tokens of each of its n = min(nv, KG) groups rsel[s][0 .. n) (kLcPfSelect LIST), then the tail
  // [4 floor((p + 1) / 4), p]. Tiles of 8 tokens (no masked work except the last tile), simdgroup j of NSG takes tiles
  // j, j + NSG, ..; per tile (K/V staged in its own padded threadgroup tile, S = Q K^T with fp16 MMA
  // into float, online softmax, O += P V float MMA); the NSG partial (m, l, O) are merged through threadgroup memory,
  // then og = fp16(o) * sigmoid(gate). No sharing of K/V loads between queries other than through the caches.
  // KQ > 0: INT8 cache rows, dequantized to their fp16 values when staged (engine_header.metal q4_kv8_get8).
  // KVS: K and V of a tile staged one after the other in one buffer (half the threadgroup memory per simdgroup: more
  // threadgroups per core; same arithmetic). QR: the query fragments are loaded into registers once and the staging
  // buffers reuse the query's threadgroup memory (less memory again; same arithmetic).
  // Grid (S * NSG * 32, 2, 1), threadgroup (NSG * 32, 1, 1).
  constexpr int D = 256, LT = D + 8;
  constexpr int STG = (KVS ? 1 : 2) * 8 * LT;          // staging halves per simdgroup
  constexpr int PARK = 8 * D + 16;                     // floats parked per simdgroup > 0 for the merge
  constexpr int QB = QR ? 0 : 8 * LT;                  // halves kept for the query during the loop
  constexpr int P0 = (QB + NSG * STG) * 2 > 8 * LT * 2 ? (QB + NSG * STG) * 2 : 8 * LT * 2;
  constexpr int POOL = P0 > (NSG - 1) * PARK * 4 ? P0 : (NSG - 1) * PARK * 4;
  threadgroup uchar pool[POOL];
  threadgroup half* Qs = (threadgroup half*)pool;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int s = threadgroup_position_in_grid.x, kvh = threadgroup_position_in_grid.y;
  const int off = lp[9], cap = lp[2];
  const int pos = off + s;
  const int nv = min(lp[1], (pos + 1) >> 2);
  const int nsel = min(nv, KG);
  const int tail0 = 4 * ((pos + 1) >> 2);
  const int N = nsel * 4 + (pos - tail0 + 1);
  const device int* rs = rsel + size_t(s) * KG;
  for (uint i = thread_index_in_threadgroup; i < 8 * D / 8; i += NSG * 32)
    *(threadgroup uint4*)(Qs + (i / 32) * LT + (i % 32) * 8) = ((const device uint4*)(q + (size_t(s) * 16 + kvh * 8) * D))[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 qf[QR ? D / 8 : 1];
  if (QR) {
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < (QR ? D / 8 : 0); k++) simdgroup_load(qf[k], Qs + k * 8, LT);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // the staging buffers overwrite Qs
  }
  const short2 fc = lc_frag_coord(lane);
  simdgroup_float8x8 of[D / 8];
  _Pragma("clang loop unroll(full)")
  for (int k = 0; k < D / 8; k++) of[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  float mrow = lc_finite_min, lrow = 0;
  const device half* kbase = kc + size_t(kvh) * cap * D;
  const device half* vbase = vc + size_t(kvh) * cap * D;
  threadgroup half* kt = Qs + QB + sg * STG;
  threadgroup half* vt = KVS ? kt : kt + 8 * LT;
  const int r = lane >> 2, c4 = lane & 3;
  for (int i = int(sg) * 8; i < N; i += NSG * 8) {
    const int ii = i + r;
    int tok = -1;
    if (ii < N) tok = ii < nsel * 4 ? rs[ii >> 2] * 4 + (ii & 3) : tail0 + (ii - nsel * 4);
    // stage the tile's K (which = 0) and / or V (which = 1) rows
    auto stage = [&](int w0, int w1) {
      if constexpr (KQ == 0) {
      const int prow = kv_row<LP>(pt, max(tok, 0));
      const device uint4* ks = (const device uint4*)(kbase + size_t(prow) * D) + c4 * 8;
      const device uint4* vs = (const device uint4*)(vbase + size_t(prow) * D) + c4 * 8;
      threadgroup uint4* kd = (threadgroup uint4*)(kt + r * LT) + c4 * 8;
      threadgroup uint4* vd = (threadgroup uint4*)(vt + r * LT) + c4 * 8;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 8; j++) {
        if (w0 == 0) kd[j] = tok >= 0 ? ks[j] : uint4(0);
        if (w1 == 1) vd[j] = tok >= 0 ? vs[j] : uint4(0);
      }
      } else {
      constexpr int ROW8 = q4_kv_row<D, KQ>();
      const size_t ro = (size_t(kvh) * cap + kv_row<LP>(pt, max(tok, 0))) * ROW8;
      const device char* k8 = (const device char*)kc + ro;
      const device char* v8 = (const device char*)vc + ro;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < 8; j++) {
        const int d = c4 * 64 + j * 8;
        half kh[8], vh[8];
        if (w0 == 0) {
          q4_kv8_get8<D, KQ>(k8, d, kh);
          threadgroup half4* kd = (threadgroup half4*)(kt + r * LT + d);
          kd[0] = tok >= 0 ? half4(kh[0], kh[1], kh[2], kh[3]) : half4(0);
          kd[1] = tok >= 0 ? half4(kh[4], kh[5], kh[6], kh[7]) : half4(0);
        }
        if (w1 == 1) {
          q4_kv8_get8<D, KQ>(v8, d, vh);
          threadgroup half4* vd = (threadgroup half4*)(vt + r * LT + d);
          vd[0] = tok >= 0 ? half4(vh[0], vh[1], vh[2], vh[3]) : half4(0);
          vd[1] = tok >= 0 ? half4(vh[4], vh[5], vh[6], vh[7]) : half4(0);
        }
      }
      }
    };
    if (KVS) stage(0, 0); else stage(0, 1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 sm = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < D / 8; k++) {
      simdgroup_half8x8 qq, kk;
      if (QR) qq = qf[k];
      else simdgroup_load(qq, Qs + k * 8, LT);
      simdgroup_load(kk, kt + k * 8, LT, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(sm, qq, kk, sm);
    }
    const bool v0 = i + fc.x < N, v1 = i + fc.x + 1 < N;
    const float s0 = sm.thread_elements()[0] * 0.0625f, s1 = sm.thread_elements()[1] * 0.0625f;
    float mx = metal::max(v0 ? s0 : lc_finite_min, v1 ? s1 : lc_finite_min);
    mx = metal::max(mx, simd_shuffle_xor(mx, 1));
    mx = metal::max(mx, simd_shuffle_xor(mx, 8));
    const float mn = metal::max(mrow, mx);
    const float factor = fast::exp(mrow - mn);
    const float p0 = v0 ? fast::exp(s0 - mn) : 0.f, p1 = v1 ? fast::exp(s1 - mn) : 0.f;
    float rsum = p0 + p1;
    rsum += simd_shuffle_xor(rsum, 1);
    rsum += simd_shuffle_xor(rsum, 8);
    lrow = lrow * factor + rsum;
    mrow = mn;
    simdgroup_float8x8 pm;
    pm.thread_elements()[0] = p0;
    pm.thread_elements()[1] = p1;
    if (KVS) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      stage(1, 1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < D / 8; k++) {
      of[k].thread_elements()[0] *= factor;
      of[k].thread_elements()[1] *= factor;
      simdgroup_float8x8 vf;
      vf.thread_elements()[0] = float(vt[fc.y * LT + k * 8 + fc.x]);
      vf.thread_elements()[1] = float(vt[fc.y * LT + k * 8 + fc.x + 1]);
      simdgroup_multiply_accumulate(of[k], pm, vf, of[k]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // merge the NSG partials: simdgroups > 0 park (m, l, O) (8 x 256 floats + 16 floats each) in the pool (after every
  // simdgroup is done with its staging memory)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* park = (threadgroup float*)pool + (int(sg) - 1) * PARK;
  if (sg > 0) {
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < D / 8; k++) {
      park[fc.y * D + k * 8 + fc.x] = of[k].thread_elements()[0];
      park[fc.y * D + k * 8 + fc.x + 1] = of[k].thread_elements()[1];
    }
    if ((lane & 9) == 0) {
      park[8 * D + fc.y * 2] = mrow;
      park[8 * D + fc.y * 2 + 1] = lrow;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0) return;
  for (int j = 1; j < NSG; j++) {
    threadgroup const float* pk = (threadgroup const float*)pool + (j - 1) * PARK;
    const float m2 = pk[8 * D + fc.y * 2], l2 = pk[8 * D + fc.y * 2 + 1];
    const float mn = metal::max(mrow, m2);
    const float f1 = fast::exp(mrow - mn), f2 = fast::exp(m2 - mn);
    lrow = lrow * f1 + l2 * f2;
    mrow = mn;
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < D / 8; k++) {
      of[k].thread_elements()[0] = of[k].thread_elements()[0] * f1 + pk[fc.y * D + k * 8 + fc.x] * f2;
      of[k].thread_elements()[1] = of[k].thread_elements()[1] * f1 + pk[fc.y * D + k * 8 + fc.x + 1] * f2;
    }
  }
  const float il = lrow == 0 ? 0.f : 1.0f / lrow;
  const int h = kvh * 8 + fc.y;
  _Pragma("clang loop unroll(full)")
  for (int k = 0; k < D / 8; k++) {
    for (int e = 0; e < 2; e++) {
      const int d = k * 8 + fc.x + e;
      half ov = static_cast<half>(of[k].thread_elements()[e] * il);
      og[size_t(s) * 16 * D + h * D + d] = ov * lc_sigmoid(qg[size_t(s) * 16 * 2 * D + h * 2 * D + D + d]);
    }
  }
