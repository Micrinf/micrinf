// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Output head: lm_head candidate rescoring, block top-k of the logits, repetition penalty.
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: arg_reduce.metal (argmax), reduction orders, quantized.h (affine_dequantize, affine_quantize))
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
// ===== head_block_topk
  // Block top-k by radix select (instead of a full bitonic sort): for row m = threadgroup y and vocabulary
  // block b, the TOPK largest (value, index) keys of approx[m V + b BLOCK ...] (the same unique keys as the sort: fp16
  // order bits << 16 | (0xFFFF - i), entries past V are 0) found by 4 passes of an 8-bit histogram from the top byte;
  // their indices (clamped to V - 1) are written to cand[(m NB + b) TOPK ...] in arbitrary order (the downstream exact
  // rows and scatter do not depend on the order). Grid (NB * TPG, R, 1), threadgroup (TPG, 1, 1), BLOCK % TPG == 0.
  constexpr uint NB = (V + BLOCK - 1) / BLOCK;
  constexpr uint TPG = 256;
  constexpr uint KPT = BLOCK / TPG;
  threadgroup atomic_uint hist[256];
  threadgroup uint sel[2];
  threadgroup atomic_uint cnt;
  uint tid = thread_position_in_threadgroup.x, b = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const device half* ap = approx + size_t(m) * V;
  uint key[KPT];
  for (uint j = 0; j < KPT; ++j) {
    uint i = j * TPG + tid;
    uint gi = b * BLOCK + i;
    uint k = 0;
    if (gi < V) {
      ushort bits = as_type<ushort>(ap[gi]);
      ushort ord = (bits & 0x8000) ? ushort(~bits) : ushort(bits | 0x8000);
      k = (uint(ord) << 16) | (0xFFFFu - i);
    }
    key[j] = k;
  }
  uint prefix = 0, mask = 0, kk = TOPK;
  for (uint pass = 0; pass < 4; ++pass) {
    const uint shift = 24 - 8 * pass;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < KPT; ++j)
      if ((key[j] & mask) == prefix) atomic_fetch_add_explicit(&hist[(key[j] >> shift) & 255u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      // bins in descending digit order: lane l holds digits 255 - 8 l .. 255 - 8 l - 7
      uint c[8], tot = 0;
      for (uint q = 0; q < 8; ++q) { c[q] = atomic_load_explicit(&hist[255 - 8 * lane - q], memory_order_relaxed); tot += c[q]; }
      uint before = simd_prefix_exclusive_sum(tot);
      if (before < kk && kk <= before + tot) {
        uint acc = before;
        for (uint q = 0; q < 8; ++q) {
          if (acc + c[q] >= kk) { sel[0] = 255 - 8 * lane - q; sel[1] = kk - acc; break; }
          acc += c[q];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= sel[0] << shift;
    mask |= 255u << shift;
    kk = sel[1];
  }
  // prefix is now the TOPK-th largest key (keys are unique): select every key >= it
  if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < KPT; ++j) {
    if (key[j] >= prefix) {
      uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      uint li = 0xFFFFu - (key[j] & 0xFFFFu);
      if (pos < TOPK) cand[(size_t(m) * NB + b) * TOPK + pos] = int(min(b * BLOCK + li, uint(V - 1)));
    }
  }
// ===== head_rescore
  // lm_head stage 2: the exact logits of the M candidate rows idx[] from the rows1 tensor (row r: segs K / 128 of NW
  // words), x' = xr [K] (dense_trellis_rotate), scattered into logits[row]. One simdgroup per candidate: lane = segment
  // group as c8_row_dot (L = min(K / 128, 32) lanes per row, 32 / L rows per simdgroup). Grid (ceil(M / (8 32 / L)) *
  // 256, 1, 1), threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, SPL = S / L, RPS = 32 / L;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint m = (threadgroup_position_in_grid.x * 8 + sg) * RPS + lane / L;
  const bool live = m < M;
  const uint row = live ? uint(idx[m]) : 0u;
  const uint gl = lane % L;
  float acc = 0.0f;
  if (live) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < SPL; ++q) {
      const uint g = gl + q * L;
      acc += c8_seg<DenseCodec<CK>, 1, 1, FA>(w + (size_t(row) * S + g) * DenseCodec<CK>::NW, c8_xs_dev{(const device half2*)xr + g * 64, 0})[0];
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint o = L / 2; o > 0; o >>= 1) acc += simd_shuffle_xor(acc, ushort(o));
  if (live && gl == 0) logits[row] = half(acc * sc[row]);
// ===== head_rescore_rows
  // lm_head stage 2 of R rows: exact[m] = the logit of candidate row idx[m] of row m / MPR (x' at xr + (m / MPR) XS),
  // head_rescore' arithmetic. Grid (ceil(M / (8 32 / L)) * 256, 1, 1), threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, SPL = S / L, RPS = 32 / L;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint m = (threadgroup_position_in_grid.x * 8 + sg) * RPS + lane / L;
  const bool live = m < M;
  const uint row = live ? uint(idx[m]) : 0u;
  const uint gl = lane % L;
  const device half2* x = (const device half2*)(xr + (live ? m / MPR : 0) * XS);
  float acc = 0.0f;
  if (live) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < SPL; ++q) {
      const uint g = gl + q * L;
      acc += c8_seg<DenseCodec<CK>, 1, 1, FA>(w + (size_t(row) * S + g) * DenseCodec<CK>::NW, c8_xs_dev{x + g * 64, 0})[0];
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint o = L / 2; o > 0; o >>= 1) acc += simd_shuffle_xor(acc, ushort(o));
  if (live && gl == 0) exact[m] = half(acc * sc[row]);
// ===== head_penalty_topk
  // Presence penalty, stage 1: head_block_topk over penalized keys. Word layout (engine/penalty.rs, PH = 16 header
  // words, FL = 16 flagged rows, W = ceil(V / 32)): P = as_type<float>(pen[0]); entry i of row m is penalized when
  // bit i of the bitmap pen[PH ...] is set (vocabulary-A indices generated so far in this response) or i == pen[1 + e]
  // for a bit e of row m's path mask AM (the verify inputs of the rows on row m's path: rows 1..m of a chain, the
  // ancestors of a tree row; decode: none). A penalized entry is ranked by fp16(float(approx) - P), the value
  // head_penalty_argmax writes for it, so the candidates are the per-block top TOPK of the penalized approximate
  // logits. P == 0: exactly head_block_topk. approx is not written.
  // Allowed-token mask (constrained decoding): when pen[PH + W] != 0, entry i is allowed iff bit i of
  // pen[PH + 1 + W ...] is set; a disallowed entry gets the key 0xFFFF - i (below every allowed key, still unique), so
  // a block's candidates are its top TOPK allowed entries (then disallowed fillers). Mask off: unchanged.
  // Script-switch penalty: B = as_type<float>(pen[PH + 1 + 2W]); when B != 0 and row m < FL has a flag
  // pen[PH + 2 + 2W + m] != 0, every entry i with bit i of the Latin bitmap pen[PH + 2 + FL + 2W ...] set is also
  // penalized: the shift is s = P (presence hit) + B (Latin), applied as fp16(float(approx) - s). B == 0: unchanged.
  // Banned tokens: when pen[PH + 2 + FL + 3W] != 0, entry i is banned iff bit i of the ban bitmap
  // pen[PH + 4 + 2FL + 3W ...] is set, or i == pen[PH + 3 + FL + 3W] (the once token) and row m < FL has its flag
  // pen[PH + 4 + FL + 3W + m] != 0; a banned entry is ranked like a disallowed one (key 0xFFFF - i). Ban off: unchanged.
  // DRY penalty (engine/repeat.rs): when pen[DW] != 0 (DW = PH + 4 + 2FL + 4W), row m < FL has n = pen[DW + 1 + m]
  // (<= 16) entries (index, amount f32 bits) at pen[DW + 1 + FL + 32 m ...]; an entry's index is also shifted by its
  // amount D: s = P (presence hit) + B (Latin) + D. DRY off or no entries: unchanged. Path masks: pen[DW + 1 + 33 FL + m].
  // Foreign-script penalty (engine/script.rs): F = as_type<float>(pen[XW]) (XW = DW + 1 + 34 FL); when F != 0, row
  // m < FL has the group mask GM = pen[XW + 3 + m], and entry i whose group g (4 bits at pen[XW + 3 + FL + i / 8],
  // bits 4 (i % 8) ..) has its bit set in GM is shifted by F too, or by Fw = pen[XW + 1] when bit g of the allowed
  // groups pen[XW + 2] is set. F == 0 or no bit: unchanged.
  // Grid (NB * TPG, R, 1), threadgroup (TPG, 1, 1), BLOCK % TPG == 0.
  constexpr uint NB = (V + BLOCK - 1) / BLOCK;
  constexpr uint TPG = 256;
  constexpr uint KPT = BLOCK / TPG;
  threadgroup atomic_uint hist[256];
  threadgroup uint sel[2];
  threadgroup atomic_uint cnt;
  uint tid = thread_position_in_threadgroup.x, b = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const device half* ap = approx + size_t(m) * V;
  const float P = as_type<float>(pen[0]);
  constexpr uint W = (V + 31) / 32;
  constexpr uint PH = 16, FL = 16;  // header words (P + 15 drafts), rows with flags (engine/penalty.rs)
  const bool MK = pen[PH + W] != 0u;
  const float B = as_type<float>(pen[PH + 1 + 2 * W]);
  const bool SL = B != 0.0f && m < FL && pen[PH + 2 + 2 * W + m] != 0u;
  const bool BN = pen[PH + 2 + FL + 3 * W] != 0u;
  const uint BO = BN && m < FL && pen[PH + 4 + FL + 3 * W + m] != 0u ? pen[PH + 3 + FL + 3 * W] : 0xFFFFFFFFu;
  const uint DW = PH + 4 + 2 * FL + 4 * W, DL = DW + 1 + FL + 32 * m;
  const uint DN = pen[DW] != 0u && m < FL ? min(pen[DW + 1 + m], 16u) : 0u;
  const uint AM = m < FL ? pen[DW + 1 + FL + 32 * FL + m] : 0u;  // the draft rows on row m's path (bit e: row e + 1)
  const uint XW = DW + 1 + 34 * FL;
  const float F = as_type<float>(pen[XW]);
  const uint GM = F != 0.0f && m < FL ? pen[XW + 3 + m] : 0u;
  const float FW = as_type<float>(pen[XW + 1]);
  const uint GA = pen[XW + 2];
  uint mine = 0;  // the DRY entries in this thread's slots of the block
  for (uint e = 0; e < DN; ++e) {
    uint di = pen[DL + 2 * e];
    if (di / BLOCK == b && (di % BLOCK) % TPG == tid) mine |= 1u << e;
  }
  uint key[KPT];
  for (uint j = 0; j < KPT; ++j) {
    uint i = j * TPG + tid;
    uint gi = b * BLOCK + i;
    uint k = 0;
    if (gi < V && ((MK && ((pen[PH + 1 + W + (gi >> 5)] >> (gi & 31u)) & 1u) == 0u) ||
                   (BN && (((pen[PH + 4 + 2 * FL + 3 * W + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u || gi == BO)))) {
      k = 0xFFFFu - i;
    } else if (gi < V) {
      half x = ap[gi];
      float s = 0.0f;
      if (P != 0.0f) {
        bool hit = ((pen[PH + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u;
        for (uint q = AM; q != 0u; q &= q - 1u) hit = hit || pen[1 + ctz(q)] == gi;
        if (hit) s = P;
      }
      if (SL && ((pen[PH + 2 + FL + 2 * W + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u) s += B;
      if (GM != 0u) {
        const uint g = (pen[XW + 3 + FL + (gi >> 3)] >> (4u * (gi & 7u))) & 15u;
        if (((GM >> g) & 1u) != 0u) s += ((GA >> g) & 1u) != 0u ? FW : F;
      }
      for (uint q = mine; q != 0u; q &= q - 1u) {
        uint e = ctz(q);
        if (pen[DL + 2 * e] == gi) s += as_type<float>(pen[DL + 2 * e + 1]);
      }
      if (s != 0.0f) x = static_cast<half>(float(x) - s);
      ushort bits = as_type<ushort>(x);
      ushort ord = (bits & 0x8000) ? ushort(~bits) : ushort(bits | 0x8000);
      k = (uint(ord) << 16) | (0xFFFFu - i);
    }
    key[j] = k;
  }
  uint prefix = 0, mask = 0, kk = TOPK;
  for (uint pass = 0; pass < 4; ++pass) {
    const uint shift = 24 - 8 * pass;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < KPT; ++j)
      if ((key[j] & mask) == prefix) atomic_fetch_add_explicit(&hist[(key[j] >> shift) & 255u], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      uint c[8], tot = 0;
      for (uint q = 0; q < 8; ++q) { c[q] = atomic_load_explicit(&hist[255 - 8 * lane - q], memory_order_relaxed); tot += c[q]; }
      uint before = simd_prefix_exclusive_sum(tot);
      if (before < kk && kk <= before + tot) {
        uint acc = before;
        for (uint q = 0; q < 8; ++q) {
          if (acc + c[q] >= kk) { sel[0] = 255 - 8 * lane - q; sel[1] = kk - acc; break; }
          acc += c[q];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= sel[0] << shift;
    mask |= 255u << shift;
    kk = sel[1];
  }
  if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < KPT; ++j) {
    if (key[j] >= prefix) {
      uint pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      uint li = 0xFFFFu - (key[j] & 0xFFFFu);
      if (pos < TOPK) cand[(size_t(m) * NB + b) * TOPK + pos] = int(min(b * BLOCK + li, uint(V - 1)));
    }
  }
// ===== head_penalty_argmax
  // Presence penalty, final values + greedy pick (draft_mtp_argmax with the penalty): for row m = threadgroup y, every
  // penalized entry i (as in head_penalty_topk) of logits[m VP ...] is replaced in place by fp16(float(logit) - P) (the
  // exact INT8 value for the stage-2 candidates, the 4-bit approximation elsewhere: the same shift as stage 1), then
  // the first index of the maximum is taken (MLX argmax): out[2 m] = index (vocabulary A), out[2 m + 1] = vmap[index].
  // P == 0: exactly kArgmax / draft_mtp_argmax (nothing written). With the allowed-token mask on (head_penalty_topk),
  // every disallowed entry is set to -inf in place (so the host's sampling never picks it either). The script-switch
  // penalty B (head_penalty_topk) adds to the shift of the Latin entries of the rows whose flag is set:
  // fp16(float(logit) - s). Every banned entry (head_penalty_topk) is set to -inf in place, as a disallowed one. The
  // DRY entries of row m (head_penalty_topk) add their amounts to the shift, and so does the foreign-script penalty F
  // to the entries of the groups of row m's mask.
  // Grid (1024, R, 1), threadgroup (1024, 1, 1).
  threadgroup half bv[32];
  threadgroup int bix[32];
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint m = threadgroup_position_in_grid.y;
  device half* lg = logits + size_t(m) * VP;
  const float P = as_type<float>(pen[0]);
  constexpr uint W = (V + 31) / 32;
  constexpr uint PH = 16, FL = 16;  // header words (P + 15 drafts), rows with flags (engine/penalty.rs)
  const bool MK = pen[PH + W] != 0u;
  const float B = as_type<float>(pen[PH + 1 + 2 * W]);
  const bool SL = B != 0.0f && m < FL && pen[PH + 2 + 2 * W + m] != 0u;
  const bool BN = pen[PH + 2 + FL + 3 * W] != 0u;
  const uint BO = BN && m < FL && pen[PH + 4 + FL + 3 * W + m] != 0u ? pen[PH + 3 + FL + 3 * W] : 0xFFFFFFFFu;
  const uint DW = PH + 4 + 2 * FL + 4 * W, DL = DW + 1 + FL + 32 * m;
  const uint DN = pen[DW] != 0u && m < FL ? min(pen[DW + 1 + m], 16u) : 0u;
  const uint AM = m < FL ? pen[DW + 1 + FL + 32 * FL + m] : 0u;  // the draft rows on row m's path (bit e: row e + 1)
  const uint XW = DW + 1 + 34 * FL;
  const float F = as_type<float>(pen[XW]);
  const uint GM = F != 0.0f && m < FL ? pen[XW + 3 + m] : 0u;
  const float FW = as_type<float>(pen[XW + 1]);
  const uint GA = pen[XW + 2];
  uint mine = 0;  // the DRY entries among this thread's indices
  for (uint e = 0; e < DN; ++e) {
    if (pen[DL + 2 * e] % 1024u == tid) mine |= 1u << e;
  }
  half v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = tid; i < V; i += 1024) {
    half c = lg[i];
    uint gi = uint(i);
    if ((MK && ((pen[PH + 1 + W + (gi >> 5)] >> (gi & 31u)) & 1u) == 0u) ||
        (BN && (((pen[PH + 4 + 2 * FL + 3 * W + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u || gi == BO))) {
      c = -INFINITY;
      lg[i] = c;
    } else if (P != 0.0f || SL || GM != 0u || mine != 0u) {
      float s = 0.0f;
      if (P != 0.0f) {
        bool hit = ((pen[PH + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u;
        for (uint q = AM; q != 0u; q &= q - 1u) hit = hit || pen[1 + ctz(q)] == gi;
        if (hit) s = P;
      }
      if (SL && ((pen[PH + 2 + FL + 2 * W + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u) s += B;
      if (GM != 0u) {
        const uint g = (pen[XW + 3 + FL + (gi >> 3)] >> (4u * (gi & 7u))) & 15u;
        if (((GM >> g) & 1u) != 0u) s += ((GA >> g) & 1u) != 0u ? FW : F;
      }
      for (uint q = mine; q != 0u; q &= q - 1u) {
        uint e = ctz(q);
        if (pen[DL + 2 * e] == gi) s += as_type<float>(pen[DL + 2 * e + 1]);
      }
      if (s != 0.0f) { c = static_cast<half>(float(c) - s); lg[i] = c; }
    }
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
