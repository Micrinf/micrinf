// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Routed experts of a prefill chunk: grouped trellis GEMM on the matrix units, column tiles for few rows, router,
// expert tiles and their glue.
//
// Prefill glue for S > 1 rows (the reference Model::hidden with S > 1): the element-wise and small
// stages between the prefill GEMMs, each reproducing the MLX op sequence of the MLX reference with every fp16 rounding
// kept (the decode kernels of misc.metal / qmv.metal applied per row), plus the GPU-side routed-expert tiles and MLX's
// gemm_thin_nax. MLX-style bodies wrapped by src/prefill/kernels.rs (library header: nax_header, the engine header
// (q4_* helpers), prefill_mlx_header). prm int [1] = S (rows) unless noted.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: hadamard.h (hadamard_n), steel/gemm/kernels/steel_gemm_thin_nax.h, softmax.h)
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
// ===== experts_grouped_prefill_nax

  constexpr uint S = C / 128, G = S / 4, NBLK = C / 64, NSUB = 64 / XK, NFS = XK / 16, NSTEP = NBLK * NSUB;
  static_assert(S % 4 == 0 && XK % 16 == 0 && 64 % XK == 0, "K block");
  constexpr uint NTH = 32 * NSW * NSTK, WR = BN / NSW, FW = WR / 16, TR = BM / NSTK, FT = TR / 16;
  static_assert(FW * 16 * NSW == BN && FT * 16 * NSTK == BM && FT % 2 == 0, "tile shape");
  constexpr uint LD = XK + 8, XPT = BM * XK / (4 * NTH), LDO = BN + 8;
  static_assert(XPT * 4 * NTH == BM * XK, "X tile");
  threadgroup half xs[BM * LDO > 2 * BM * LD ? BM * LDO : 2 * BM * LD];
  const uint tile = threadgroup_position_in_grid.y, n0 = threadgroup_position_in_grid.x * BN;
  const TrellisExpert te = trellis_expert(emap, tiles[tile * 4]);   // tile: expert, first row, rows (experts_tiles_prefill)
  const int row0 = tiles[tile * 4 + 1], nr = tiles[tile * 4 + 2];
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  const short2 cc = BaseNAXFrag::get_coord();          // lane: fragment row fm (and fm + 8), columns fn .. fn + 3
  const uint fn = cc.x, fm = cc.y;
  const uint sw = sg % NSW, stk = sg / NSW;
  const uint wrow0 = n0 + sw * WR, tb = stk * TR;      // this simdgroup: W rows wrow0 .. + WR, tokens tb .. + TR
  const int ntf = (nr - int(tb) + 15) / 16;            // token fragments in use
  NAXTile<float, FW, FT> Ct;
  Ct.clear();
  // X tile of step `step` (XK permuted columns of every row) -> registers -> threadgroup buffer
  half4 xr[XPT];
  // the X rows this thread loads (fixed over the K steps): tile rows row0 + r, or with XIND rows xi[row0 + r] (the
  // tile's token rows gathered on the fly)
  const device half* xrp[XPT];
  STEEL_PRAGMA_UNROLL
  for (uint j = 0; j < XPT; ++j) {
    int r = int((tid + NTH * j) / (XK / 4));
    xrp[j] = r < nr ? x + size_t(XIND ? xi[row0 + r] : row0 + r) * C : x;
  }
  auto gload = [&](uint step) {
    STEEL_PRAGMA_UNROLL
    for (uint j = 0; j < XPT; ++j) {
      uint i = tid + NTH * j, r = i / (XK / 4), q = i % (XK / 4);
      uint blk = step / NSUB, p = (step % NSUB) * XK + q * 4, kq = blk / G, g = blk % G;
      uint col = (4 * g + (p / 4) % 4) * 128 + kq * 16 + 4 * (p / 16);
      xr[j] = int(r) < nr ? *((const device half4*)(xrp[j] + col)) : half4(0.0h);
    }
  };
  auto sstore = [&](uint buf) {
    STEEL_PRAGMA_UNROLL
    for (uint j = 0; j < XPT; ++j) {
      uint i = tid + NTH * j, r = i / (XK / 4), q = i % (XK / 4);
      *((threadgroup half4*)(xs + (buf * BM + r) * LD + q * 4)) = xr[j];
    }
  };
  // the K loop of one part codec TC_ (store::metal_header): a block = 16 states of a segment (TC_::BB bits)
  #define NAX2_KLOOP(TC_)                                                                                 \
  {                                                                                                       \
    constexpr uint NW = TC_::NW, NWB = TC_::NWB;      /* words per stream per block: 3, 4, 3, 2 at k 4, 6, 3, 2 */ \
    const device uint* V = trellis_values(bv, te, R, S);                                                  \
    uint off[FW][2];                                                                                      \
    uint wd[FW][2][NWB], wn[FW][2][NWB];              /* this block's / next block's words */             \
    STEEL_PRAGMA_UNROLL                                                                                   \
    for (uint fw = 0; fw < FW; ++fw)                                                                      \
      STEEL_PRAGMA_UNROLL                                                                                 \
      for (uint i = 0; i < 2; ++i) {                                                                      \
        uint row = wrow0 + fw * 16 + fm + 8 * i;                                                          \
        off[fw][i] = ((row >> 2) * NW * 4 + (row & 3)) * S + fn / 4;   /* rows4: [r/4][w][r%4][s] */       \
        STEEL_PRAGMA_UNROLL                                                                               \
        for (uint j = 0; j < NWB; ++j) wn[fw][i][j] = V[off[fw][i] + j * 4 * S];                          \
      }                                                                                                   \
    gload(0);                                                                                             \
    sstore(0);                                                                                            \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                      \
    for (uint blk = 0; blk < NBLK; ++blk) {                                                               \
      const uint nb = blk + 1, ng = nb % G, nk = nb / G;                                                  \
      /* the block's states start at bit BB (blk / G): mid-word (sh) unless BB % 32 == 0, shifted down */ \
      const uint sh = (TC_::BB * (blk / G)) & 31;                                                         \
      STEEL_PRAGMA_UNROLL                                                                                 \
      for (uint fw = 0; fw < FW; ++fw)                                                                    \
        STEEL_PRAGMA_UNROLL                                                                               \
        for (uint i = 0; i < 2; ++i)                                                                      \
          STEEL_PRAGMA_UNROLL                                                                             \
          for (uint j = 0; j < NWB; ++j) {                                                                \
            wd[fw][i][j] = sh ? (wn[fw][i][j] >> sh) | (j + 1 < NWB ? wn[fw][i][j + 1] << (32 - sh) : 0u) : wn[fw][i][j]; \
            uint w = trellis_wrap<TC_>(TC_::BB * nk / 32 + j);                                            \
            wn[fw][i][j] = nb < NBLK ? V[off[fw][i] + 4 * ng + w * 4 * S] : 0u;                           \
          }                                                                                               \
      STEEL_PRAGMA_UNROLL                                                                                 \
      for (uint sub = 0; sub < NSUB; ++sub) {                                                             \
        const uint step = blk * NSUB + sub;                                                               \
        if (step + 1 < NSTEP) gload(step + 1);                                                            \
        const threadgroup half* xb = xs + (step & 1) * BM * LD;                                           \
        STEEL_PRAGMA_UNROLL                                                                               \
        for (uint f = 0; f < NFS; ++f) {                                                                  \
          const uint F = sub * NFS + f;               /* quad index within the block */                   \
          NAXTile<half, FW, 1> At;                                                                        \
          STEEL_PRAGMA_UNROLL                                                                             \
          for (uint fw = 0; fw < FW; ++fw)                                                                \
            STEEL_PRAGMA_UNROLL                                                                           \
            for (uint i = 0; i < 2; ++i) {                                                                \
              half4 o;                                                                                    \
              const uint bq = trellis_off<TC_>(4 * F), wq = bq >> 5;                                      \
              if ((bq & 31) + trellis_off<TC_>(4 * F + 3) - bq + 16 <= 64)  /* compile-time after unrolling */ \
                o = trellis_quad<TC_>(wd[fw][i][wq], wd[fw][i][wq + 1], bq & 31, 4 * F);                  \
              else                                                                                        \
                o = trellis_quad_w<TC_>(wd[fw][i], bq, 4 * F);                                            \
              STEEL_PRAGMA_UNROLL                                                                         \
              for (uint j = 0; j < 4; ++j) At.frag_at(fw, 0)[i * 4 + j] = o[j];                           \
            }                                                                                             \
          STEEL_PRAGMA_UNROLL                                                                             \
          for (uint nn = 0; nn < FT; nn += 2) {                                                           \
            if (int(nn) < ntf) {                                                                          \
              NAXTile<half, 2, 1> Bt;                 /* [32 tokens][16 k] (right operand, transposed) */ \
              STEEL_PRAGMA_UNROLL                                                                         \
              for (uint h = 0; h < 2; ++h)                                                                \
                STEEL_PRAGMA_UNROLL                                                                       \
                for (uint i = 0; i < 2; ++i) {                                                            \
                  half4 v = *((const threadgroup half4*)(xb + (tb + (nn + h) * 16 + fm + 8 * i) * LD + 16 * f + fn)); \
                  STEEL_PRAGMA_UNROLL                                                                     \
                  for (uint j = 0; j < 4; ++j) Bt.frag_at(h, 0)[i * 4 + j] = v[j];                        \
                }                                                                                         \
              STEEL_PRAGMA_UNROLL                                                                         \
              for (uint fw = 0; fw < FW; ++fw)                                                            \
                BaseNAXFrag::mma(Ct.frag_at(fw, nn), Ct.frag_at(fw, nn + 1), At.frag_at(fw, 0),           \
                                 metal::bool_constant<false>{}, Bt.frag_at(0, 0), Bt.frag_at(1, 0),        \
                                 metal::bool_constant<true>{});                                           \
            }                                                                                             \
          }                                                                                               \
        }                                                                                                 \
        if (step + 1 < NSTEP) sstore((step + 1) & 1);                                                     \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                  \
      }                                                                                                   \
    }                                                                                                     \
  }
  TRELLIS_SWITCH(FMT, NAX2_KLOOP(TC))
  // epilogue: C^T * row scale -> threadgroup [token][BN] (reusing the X buffers) -> 16-byte row chunks of Y
  const device float* SB = bs + size_t(te.slot) * R;
  threadgroup half* ot = xs;
  STEEL_PRAGMA_UNROLL
  for (uint fw = 0; fw < FW; ++fw)
    STEEL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      uint rl = sw * WR + fw * 16 + fm + 8 * i;
      float scl = SB[n0 + rl];
      STEEL_PRAGMA_UNROLL
      for (uint nn = 0; nn < FT; ++nn) {
        auto fr = Ct.frag_at(fw, nn);
        STEEL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) ot[(tb + nn * 16 + fn + j) * LDO + rl] = half(fr[i * 4 + j] * scl);
      }
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < BM * BN / 8; e += NTH) {
    uint t = e / (BN / 8), c8 = e % (BN / 8);
    if (int(t) < nr) {
      const threadgroup half* src = ot + t * LDO + c8 * 8;
      device half* dst = y + size_t(row0 + t) * R + n0 + c8 * 8;
      *((device half4*)dst) = *((const threadgroup half4*)src);
      *((device half4*)(dst + 4)) = *((const threadgroup half4*)(src + 4));
    }
  }
// ===== experts_up_tiles_prefill
  // Column tiles of a prefill chunk: the experts_tiles_prefill tiles of the experts with fewer than MINR rows in the chunk (one tile
  // each; experts_grouped_prefill_nax skips them; a row's sum does not depend on its position in the tile), gate_up
  // of tile t = threadgroup y, one weight decode per 8 rows (seg_dotgn; FAST: seg_fastgn), lanes as experts_up (16 segments of the gate row,
  // 16 of the up row), y[row 2I + n] = fp16(sum * scale) as experts_grouped_prefill_nax writes it; input row of tile
  // row r = xi[r]. Grid ((512 / 8) * 256, NT, 1), threadgroup (256, 1, 1).
  constexpr uint I = M_INTER;
  const uint t = threadgroup_position_in_grid.y;
  const int nr = tiles[t * 4 + 2];
  if (nr <= 0 || tiles[t * 4 + 3] >= MINR) return;
  const int row0 = tiles[t * 4 + 1];
  const TrellisExpert te = trellis_expert(emap, tiles[t * 4]);
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint s = lane % 16, which = lane / 16;
  const uint row_w = which * I + threadgroup_position_in_grid.x * 8 + sg;
  const float scl = bs[size_t(te.slot) * 2 * I + row_w];
  const device uint4* xd = (const device uint4*)x;
  for (int c0 = 0; c0 < nr; c0 += 8) {
    const uint nm = uint(min(8, nr - c0));
    uint off[8];
    for (uint m = 0; m < 8; ++m) off[m] = uint(xi[row0 + c0 + int(min(m, nm - 1))]) * 256 + s * 16;
    float acc[8];
    TRELLIS_SWITCH(te.f, {
      auto W = trellis_row<NW, 16>(bv, te, 2 * I, row_w) + s;
      if (FAST) seg_fastgn<TC, 64>(W, xd, off, acc, nm);
      else seg_dotgn<TC, 64>(W, xd, off, acc, nm);
    })
    for (uint m = 0; m < nm; ++m) {
      float a = acc[m];
      for (uint o = 8; o > 0; o >>= 1) a += simd_shuffle_xor(a, o);
      if (s == 0) y[size_t(row0 + c0 + int(m)) * 2 * I + row_w] = half(a * scl);
    }
  }
// ===== experts_down_tiles_prefill
  // Column tiles of a prefill chunk (see experts_up_tiles_prefill): the down projection of tile t, thread = segment of
  // an output row (experts_down's 4 segments a row), input row r of the tile = x[r] (experts_swiglu_hadamard_prefill's
  // rows), y[row H + n] = fp16(sum * scale). Grid ((2048 * 4 / 256) * 256, NT, 1), threadgroup (256, 1, 1).
  constexpr uint H = M_H;
  const uint t = threadgroup_position_in_grid.y;
  const int nr = tiles[t * 4 + 2];
  if (nr <= 0 || tiles[t * 4 + 3] >= MINR) return;
  const int row0 = tiles[t * 4 + 1];
  const TrellisExpert te = trellis_expert(emap, tiles[t * 4]);
  const uint g = threadgroup_position_in_grid.x * 256 + thread_position_in_threadgroup.x;
  const uint r = g / 4, s = g % 4;
  const float scl = bs[size_t(te.slot) * H + r];
  const device uint4* xd = (const device uint4*)x;
  for (int c0 = 0; c0 < nr; c0 += 8) {
    const uint nm = uint(min(8, nr - c0));
    uint off[8];
    for (uint m = 0; m < 8; ++m) off[m] = uint(row0 + c0 + int(min(m, nm - 1))) * 64 + s * 16;
    float acc[8];
    TRELLIS_SWITCH(te.f, {
      auto W = trellis_row<NW, 4>(bv, te, H, r) + s;
      if (FAST) seg_fastgn<TC, 16>(W, xd, off, acc, nm);
      else seg_dotgn<TC, 16>(W, xd, off, acc, nm);
    })
    for (uint m = 0; m < nm; ++m) {
      float a = acc[m];
      a += simd_shuffle_xor(a, 2);
      a += simd_shuffle_xor(a, 1);
      if (s == 0) y[size_t(row0 + c0 + int(m)) * H + r] = half(a * scl);
    }
  }
// ===== experts_router_prefill
  // Router of S > 1 rows (reference Model::moe): probs = softmax(float(logits)) (MLX softmax_single_row: 64 threads x 4
  // values, fast::exp), idx = the TOPK largest probs, descending, ties to the lower index (MLX argpartition = stable
  // merge sort of -probs), w = fp16(p[idx] / sum) with the sum sequential from 0 (MLX row_reduce_small).
  // logits half [S, E]; idx int [S, TOPK], w half [S, TOPK]. Grid (64, S, 1), threadgroup (64, 1, 1).
  static_assert(E == 256, "64 threads x 4");
  threadgroup float local_max[32];
  threadgroup float local_norm[32];
  uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  float ld[4];
  const device half* in = logits + size_t(row) * E + lid * 4;
  for (int i = 0; i < 4; i++) ld[i] = float(in[i]);
  if (sg == 0) {
    local_max[lane] = -INFINITY;
    local_norm[lane] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float maxval = q4_finite_min;
  for (int i = 0; i < 4; i++) maxval = (maxval < ld[i]) ? ld[i] : maxval;
  maxval = simd_max(maxval);
  if (lane == 0) local_max[sg] = maxval;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    maxval = simd_max(local_max[lane]);
    if (lane == 0) local_max[0] = maxval;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maxval = local_max[0];
  float normalizer = 0;
  for (int i = 0; i < 4; i++) {
    float e = fast::exp(ld[i] - maxval);
    ld[i] = e;
    normalizer += e;
  }
  normalizer = simd_sum(normalizer);
  if (lane == 0) local_norm[sg] = normalizer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    normalizer = simd_sum(local_norm[lane]);
    if (lane == 0) local_norm[0] = normalizer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  normalizer = 1 / local_norm[0];
  float pv4[4];
  for (int i = 0; i < 4; i++) pv4[i] = ld[i] * normalizer;
  // top-TOPK by repeated argmax over the 64 threads (value descending, ties to the lower index: the order of a stable
  // sort of -probs; same values as a sequential scan)
  threadgroup float bvs[2];
  threadgroup int bis[2];
  threadgroup float topv[TOPK];
  threadgroup int topi[TOPK];
  for (int k = 0; k < TOPK; k++) {
    float v = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = 0; i < 4; i++) {
      if (pv4[i] > v) {  // ascending index inside the thread: the first maximum wins
        v = pv4[i];
        bi = int(lid) * 4 + i;
      }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
      float v2 = simd_shuffle_xor(v, o);
      int i2 = simd_shuffle_xor(bi, o);
      if (v2 > v || (v2 == v && i2 < bi)) {
        v = v2;
        bi = i2;
      }
    }
    if (lane == 0) {
      bvs[sg] = v;
      bis[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v0 = bvs[0], v1 = bvs[1];
    int i0 = bis[0], i1 = bis[1];
    int win = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    if (lid == 0) {
      topi[k] = win;
      topv[k] = win == i1 ? v1 : v0;
    }
    if (win / 4 == int(lid)) pv4[win % 4] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) {
    float tot = 0;
    for (int k = 0; k < TOPK; k++) tot = topv[k] + tot;
    for (int k = 0; k < TOPK; k++) {
      idx[row * TOPK + k] = topi[k];
      w[row * TOPK + k] = static_cast<half>(topv[k] / tot);
    }
  }

// ===== experts_tiles_prefill
  // GPU-side grouping of the S x TOPK (token, expert) pairs of the trellis experts (reference routed_prefill_banks without
  // the host sync): pairs counted per expert, rows assigned expert by expert (ascending id; inside an expert in any
  // order: rows are independent in the GEMM), tiles of <= TS rows (expert, first row, rows, the expert's rows), the rest of the NT
  // worst-case tiles get 0 rows (kGroupedNax threadgroups exit). Pairs of non-trellis experts get src = -1. idx int
  // [S TOPK]; emap int [256, 4] (the layer's per-expert map, store::LayerBank); tiles int [NT, 4]; tok int [S TOPK]
  // (token of a row), pw int [S TOPK] (pair of a row), src int [S TOPK] (row of a pair), cnt int [4] = {rows, tiles}.
  // One threadgroup of 1024.
  threadgroup atomic_int cntx[256];
  threadgroup int roff[256];
  threadgroup int toff[256];
  threadgroup int tot[2];
  const int S = prm[0];
  const int NP = S * TOPK;
  uint tid = thread_position_in_threadgroup.x;
  auto trellis = [&](int e) { return trellis_expert(emap, e).f >= 0; };
  for (uint e = tid; e < 256; e += 1024) atomic_store_explicit(&cntx[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < NP; i += 1024) {
    int e = idx[i];
    if (trellis(e)) atomic_fetch_add_explicit(&cntx[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int r = 0, t = 0;
    for (int e = 0; e < 256; e++) {
      int n = atomic_load_explicit(&cntx[e], memory_order_relaxed);
      roff[e] = r;
      toff[e] = t;
      r += n;
      t += (n + TS - 1) / TS;
    }
    tot[0] = r;
    tot[1] = t;
    cnt[0] = r;
    cnt[1] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) {
    int e = tid;
    int n = atomic_load_explicit(&cntx[e], memory_order_relaxed);
    for (int j = 0; j * TS < n; j++) {
      int ti = toff[e] + j;
      tiles[ti * 4 + 0] = e;
      tiles[ti * 4 + 1] = roff[e] + j * TS;
      tiles[ti * 4 + 2] = min(TS, n - j * TS);
      tiles[ti * 4 + 3] = n;
    }
    atomic_store_explicit(&cntx[e], 0, memory_order_relaxed);
  }
  for (int ti = tot[1] + tid; ti < NT; ti += 1024) {
    tiles[ti * 4 + 0] = 0;
    tiles[ti * 4 + 1] = 0;
    tiles[ti * 4 + 2] = 0;
    tiles[ti * 4 + 3] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < NP; i += 1024) {
    int e = idx[i];
    if (trellis(e)) {
      int r = roff[e] + atomic_fetch_add_explicit(&cntx[e], 1, memory_order_relaxed);
      src[i] = r;
      tok[r] = i / TOPK;
      pw[r] = i;
    } else {
      src[i] = -1;
    }
  }

// ===== experts_hadamard_prefill
  // Routed-expert input rows (reference routed_prefill_banks: xh = hadamard_transform(x * sgn), then take): xh[s] =
  // H(x[s] * sgn) (fp16 product, MLX hadamard_n<half, 2048, 16, 4>, scale 1) once per token row s < prm[0];
  // experts_grouped_prefill_nax (XIND) reads the rows of each tile through tok. One simdgroup per row (pf_hadamard_sg).
  // x, xh half [S, H]. Grid (128, ceil(S / 4), 1), threadgroup (128, 1, 1).
  constexpr short N = M_H, V = N / 32;
  const int r = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
  if (r >= prm[0]) return;
  const ushort lane = thread_index_in_simdgroup;
  const device half4* xr = (const device half4*)(x + size_t(r) * N + lane * V);
  const device half4* s4 = (const device half4*)(sgn + lane * V);
  float v[V];
  for (short q = 0; q < V / 4; q++) {
    half4 p = xr[q] * s4[q];
    for (short j = 0; j < 4; j++) v[4 * q + j] = float(p[j]);
  }
  pf_hadamard_sg<N>(v, lane);
  device half4* o = (device half4*)(xs + size_t(r) * N + lane * V);
  for (short q = 0; q < V / 4; q++) o[q] = half4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);

// ===== experts_swiglu_hadamard_prefill
  // hh[r] = hadamard_transform((silu(g) * u) * sdn) for rows r < cnt[0] (g = gu[r, :I], u = gu[r, I:], fp16 ops as the
  // reference, MLX hadamard_n<half, 512, 16, 4>), one simdgroup per row (pf_hadamard_sg). gu half [NR, 2 I]; hh half
  // [NR, I]. Grid (128, ceil(NR / 4), 1), threadgroup (128, 1, 1).
  constexpr short N = I, V = N / 32;
  const int r = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
  if (r >= cnt[0]) return;
  const ushort lane = thread_index_in_simdgroup;
  const device half4* g4 = (const device half4*)(gu + size_t(r) * 2 * N + lane * V);
  const device half4* u4 = (const device half4*)(gu + size_t(r) * 2 * N + N + lane * V);
  const device half4* d4 = (const device half4*)(sdn + lane * V);
  float v[V];
  for (short q = 0; q < V / 4; q++) {
    half4 gv = g4[q], uv = u4[q], dv = d4[q];
    for (short j = 0; j < 4; j++) {
      half a = q4_silu(gv[j]) * uv[j];
      v[4 * q + j] = float(half(a * dv[j]));
    }
  }
  pf_hadamard_sg<N>(v, lane);
  device half4* o = (device half4*)(hh + size_t(r) * N + lane * V);
  for (short q = 0; q < V / 4; q++) o[q] = half4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);

// ===== experts_swiglu_prefill
  // a[s, i] = silu(gu[s, i]) * gu[s, I + i] (fp16 ops; shared / FP16 expert). gu half [S, 2 I], a half [S, I].
  // Grid (I, S, 1).
  uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const device half* g = gu + size_t(s) * 2 * I;
  a[size_t(s) * I + i] = q4_silu(g[i]) * g[I + i];

// ===== experts_combine_prefill
  // End of the MoE block for S rows (reference routed_prefill_banks + Model::moe + the inject of Model::hidden), fp16 ops:
  //   acc = sum_k (src[s, k] >= 0 ? fp16(ye[src[s, k]] * w[s, k]) : 0)   (MLX column sum from 0, k order)
  //   SP:  acc = acc + fp16(spy[s] * w[s, k]) for the k with idx[s, k] == spe[0] (skipped otherwise; the reference adds * 0)
  //   z = acc + fp16(sigmoid(sg[s]) * sh[s])
  //   hx[s, r H + c] = hx[s, r H + c] + fp16(z * inj[s, r])
  // Grid (H, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  half acc = 0;
  for (int k = 0; k < KE; k++) {
    int r = src[s * KE + k];
    half p = r >= 0 ? half(ye[size_t(r) * H + c] * w[s * KE + k]) : half(0);
    acc = p + acc;
  }
  if (SP) {
    for (int k = 0; k < KE; k++) {
      if (idx[s * KE + k] == spe[0]) {
        half p = spy[size_t(s) * H + c] * w[s * KE + k];
        acc = acc + p;
      }
    }
  }
  half sgm = q4_sigmoid(sg[s]);
  half ps = sgm * sh[size_t(s) * H + c];
  half z = acc + ps;
  for (int r = 0; r < NS; r++) {
    half p = z * inj[s * NS + r];
    size_t o = (size_t(s) * NS + r) * H + c;
    hx[o] = hx[o] + p;
  }

// ===== experts_combine_rms_prefill
  // experts_combine_prefill followed by hyper_rms of the next hyper-connection (the next layer's attn hyper or the
  // final mixer) for the NS streams of token s in one threadgroup: per column (thread lid: columns 4 lid .. 4 lid + 3)
  // z as experts_combine_prefill, hx[s, r H + c] += fp16(z * inj[s, r]) for the NS streams, then hn of every stream
  // with hyper_rms's arithmetic and reduction order (see hyper_inject_rms_prefill). Inputs as experts_combine_prefill +
  // w half [NS H]; outputs hx (in place), hn half [S, NS H]. Grid (512, S, 1), threadgroup (512, 1, 1).
  constexpr int NR = 4;
  static_assert(H == 512 * NR, "512 threads x 4 values");
  threadgroup float local_inv_mean[NS];
  threadgroup float local_sums[NS][32];
  const uint lid = thread_position_in_threadgroup.x, s = threadgroup_position_in_grid.y;
  const uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  float accs[NS];
  float thread_x[NS][NR];
  for (int r = 0; r < NS; r++) accs[r] = 0;
  const half sgm = q4_sigmoid(sg[s]);
  for (int i = 0; i < NR; i++) {
    const uint c = lid * NR + i;
    half acc = 0;
    for (int k = 0; k < KE; k++) {
      int rr = src[s * KE + k];
      half p = rr >= 0 ? half(ye[size_t(rr) * H + c] * w[s * KE + k]) : half(0);
      acc = p + acc;
    }
    if (SP) {
      for (int k = 0; k < KE; k++) {
        if (idx[s * KE + k] == spe[0]) {
          half p = spy[size_t(s) * H + c] * w[s * KE + k];
          acc = acc + p;
        }
      }
    }
    half ps = sgm * sh[size_t(s) * H + c];
    half z = acc + ps;
    for (int r = 0; r < NS; r++) {
      half p = z * inj[s * NS + r];
      size_t o = (size_t(s) * NS + r) * H + c;
      half nv = hx[o] + p;
      hx[o] = nv;
      thread_x[r][i] = nv;
    }
  }
  for (int r = 0; r < NS; r++) {
    float a = 0;
    for (int i = 0; i < NR; i++) a += thread_x[r][i] * thread_x[r][i];
    accs[r] = simd_sum(a);
  }
  if (simd_group_id == 0)
    for (int r = 0; r < NS; r++) local_sums[r][simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0)
    for (int r = 0; r < NS; r++) local_sums[r][simd_group_id] = accs[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    for (int r = 0; r < NS; r++) {
      float a = simd_sum(local_sums[r][simd_lane_id]);
      if (simd_lane_id == 0) local_inv_mean[r] = metal::precise::rsqrt(a / H + 1e-6f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = 0; r < NS; r++) {
    const device half* wr = nw + r * H + lid * NR;
    device half* hr = hn + (size_t(s) * NS + r) * H + lid * NR;
    for (int i = 0; i < NR; i++) {
      float n = thread_x[r][i] * local_inv_mean[r];
      hr[i] = static_cast<half>(n * (1.0f + float(wr[i])));
    }
  }

// ===== experts_rows_int8_prefill
  // The rows of x [.., K] as INT8 with one scale per row: ts = the row's largest value / 127, q = rint(x / ts)
  // (experts' INT8 tiles). Grid (K / 8, rows, 1), threadgroup (K / 8, 1, 1).
  threadgroup float part[K / 256];
  const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.y;
  const device half4* xi = (const device half4*)(x + size_t(t) * K + tid * 8);
  const half4 a = xi[0], b = xi[1];
  const half4 m4 = metal::max(metal::abs(a), metal::abs(b));
  float m = simd_max(float(metal::max(metal::max(m4.x, m4.y), metal::max(m4.z, m4.w))));
  if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = 1e-20f;
  for (uint i = 0; i < K / 256; ++i) m = metal::max(m, part[i]);
  if (tid == 0) ts[t] = m / 127.0f;
  const float f = 127.0f / m;
  device char4* o = (device char4*)(q + size_t(t) * K + tid * 8);
  o[0] = char4(metal::rint(float4(a) * f));
  o[1] = char4(metal::rint(float4(b) * f));
