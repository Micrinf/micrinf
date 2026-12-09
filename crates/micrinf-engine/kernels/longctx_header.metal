// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: unary_ops.h (Sigmoid), steel/gemm/mma.h (simdgroup fragment layout))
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
// Helpers of the long-context kernels (src/longctx, longctx_prefill.metal). No `// =====`
// sections in this file, so build.rs emits nothing for it; src/longctx includes it with include_str!. Every name is
// prefixed lc_ so the bodies can also run under mx.fast.metal_kernel next to MLX's utils.h or the engine header.

constant constexpr float lc_finite_min = -3.40282346638528859811704183484516925e+38f;  // MLX Limits<float>::finite_min

template <typename T>
inline T lc_sigmoid(T x) {  // MLX Sigmoid (as q4_sigmoid of engine_header.metal)
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// ---------------------------------------------------------------- top-k selection over indexer scores
// Indexer scores are sums of relus, so >= 0 (+0 or -0 only for an all-zero row): the float bits without the sign bit
// order them like the floats. Ties (equal keys) are broken by the lower group index (as MLX argpartition, a stable
// sort of -score).
inline uint lc_key(float s) {
  return as_type<uint>(s) & 0x7FFFFFFFu;
}
constant constexpr int LC_HB = 12;               // first-level histogram: top 12 bits of the 31-bit key
constant constexpr int LC_HSHIFT = 31 - LC_HB;   // 19 (8 exponent + 4 mantissa bits: bins 1/16 octave wide)
constant constexpr int LC_NB = 1 << LC_HB;       // 4096 bins

// Threadgroup-wide exclusive prefix sum of one value per thread (NT threads, NT / 32 <= 32 simdgroups). scratch: 32
// uints. Returns the sum of v over threads < tid; total = sum over all threads. Ends with a barrier (scratch reusable).
template <int NT>
inline uint lc_tg_exclusive_sum(uint v, threadgroup uint* scratch, uint sg, uint lane, thread uint& total) {
  constexpr int NS = NT / 32;
  uint inc = simd_prefix_inclusive_sum(v);
  if (lane == 31) scratch[sg] = inc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint s = lane < uint(NS) ? scratch[lane] : 0u;
    scratch[lane] = simd_prefix_inclusive_sum(s);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = scratch[NS - 1];
  uint before = sg == 0 ? 0u : scratch[sg - 1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before + inc - v;
}

// Finds the bin b of an NBINS-bin histogram (bin index increasing with the key) that holds the K-th largest key:
// count(bins > b) < K <= count(bins >= b); requires total >= K. hist(i) returns bin i's count. Thread tid covers PER
// consecutive bins from the top. res[0] = b, res[1] = count(bins > b). Every thread returns after a barrier.
template <int NT, int NBINS, typename H>
inline void lc_find_bin(H hist, uint K, threadgroup uint* scratch, threadgroup uint* res, uint tid, uint sg, uint lane) {
  constexpr int PER = NBINS >= NT ? NBINS / NT : 1;
  uint hv[PER];
  uint c = 0;
  for (int j = 0; j < PER; j++) {
    int bin = NBINS - 1 - int(tid) * PER - j;
    hv[j] = bin >= 0 ? hist(bin) : 0u;
    c += hv[j];
  }
  uint total;
  uint before = lc_tg_exclusive_sum<NT>(c, scratch, sg, lane, total);
  if (before < K && before + c >= K) {  // exactly one thread
    uint acc = before;
    for (int j = 0; j < PER; j++) {
      if (acc + hv[j] >= K) {
        res[0] = uint(NBINS - 1 - int(tid) * PER - j);
        res[1] = acc;
        break;
      }
      acc += hv[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Top-K of the n scores sc(0..n-1) (n > K), given the first-level bin bs (res of lc_find_bin over the 12-bit histogram)
// and above = count(bins > bs). Calls emit(i) once for each selected index (any thread, any order). Pass 1 scans the
// scores once: bin > bs -> emit; bin == bs -> candidate list (CAPC entries of threadgroup memory). If the candidates fit,
// each candidate's rank among them (by key desc, index asc) decides (O(m^2 / NT), m is ~1 % of n for smooth score
// distributions). Otherwise (many equal or nearly equal scores, e.g. thousands of exact zeros) two more radix levels
// (9 + 10 bits) over the scores find the exact threshold key and the equal keys are taken in index order.
// cand: CAPC ulongs (also used as a 1024-bin histogram by the fallback); scratch: 32 uints; res: 4 uints; cnt: 1 atomic.
template <int NT, int CAPC, typename S, typename E>
inline void lc_select_rest(S sc, int n, uint K, uint bs, uint above, E emit, threadgroup ulong* cand,
                           threadgroup atomic_uint* cnt, threadgroup uint* scratch, threadgroup uint* res, uint tid, uint sg,
                           uint lane) {
  if (tid == 0) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < n; i += NT) {
    uint k = lc_key(sc(i));
    uint b = k >> LC_HSHIFT;
    if (b > bs) {
      emit(i);
    } else if (b == bs) {
      uint slot = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
      if (slot < uint(CAPC)) cand[slot] = (ulong(k) << 32) | ulong(~uint(i));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint m = atomic_load_explicit(cnt, memory_order_relaxed);
  uint need = K - above;
  if (m <= uint(CAPC)) {
    for (uint c = tid; c < m; c += NT) {
      ulong v = cand[c];
      uint r = 0;
      for (uint j = 0; j < m; j++) r += cand[j] > v ? 1u : 0u;
      if (r < need) emit(int(~uint(v & 0xFFFFFFFFul)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  // fallback: refine the threshold inside bin bs with two more radix levels over the scores
  threadgroup atomic_uint* h2 = (threadgroup atomic_uint*)cand;
  uint prefix = bs << LC_HSHIFT, pmask = uint(LC_NB - 1) << LC_HSHIFT;
  for (int level = 0; level < 2; level++) {
    const int shift = level == 0 ? 10 : 0;
    const int nb = level == 0 ? 512 : 1024;
    for (int i = tid; i < nb; i += NT) atomic_store_explicit(&h2[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < n; i += NT) {
      uint k = lc_key(sc(i));
      if ((k & pmask) == prefix) atomic_fetch_add_explicit(&h2[(k >> shift) & uint(nb - 1)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto hl = [&](int b) -> uint { return b < nb ? atomic_load_explicit(&h2[b], memory_order_relaxed) : 0u; };
    lc_find_bin<NT, 1024>(hl, need, scratch, res, tid, sg, lane);
    prefix |= res[0] << shift;
    pmask |= uint(nb - 1) << shift;
    need -= res[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // prefix = the exact threshold key; take keys above it (inside bin bs) and the first `need` equal ones by index
  const int per = (n + NT - 1) / NT;
  const int i0 = int(tid) * per, i1 = min(n, i0 + per);
  uint neq = 0;
  for (int i = i0; i < i1; i++) {
    uint k = lc_key(sc(i));
    if ((k >> LC_HSHIFT) == bs) {
      if (k > prefix) emit(i);
      neq += k == prefix ? 1u : 0u;
    }
  }
  uint total;
  uint before = lc_tg_exclusive_sum<NT>(neq, scratch, sg, lane, total);
  for (int i = i0; i < i1 && before < need; i++) {
    if (lc_key(sc(i)) == prefix) {
      emit(i);
      before++;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// MLX simdgroup 8x8 fragment layout (steel mma.h get_coord): lane holds row fm, columns fn and fn + 1. The 4 lanes of
// one row differ in lane bits 0 and 3 (shuffle_xor 1 and 8 reduce over a row).
inline short2 lc_frag_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2{fn, fm};
}
