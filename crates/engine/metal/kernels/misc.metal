// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: quantized.h (affine_dequantize, affine_quantize), arg_reduce.metal (argmax), reduction orders)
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
// ===== kEmbed
  // residual bus of a new token: hx[s * H + i] = row[i] for the NS hyper-connection streams. Grid (H, 1, 1).
  uint i = thread_position_in_grid.x;
  half v = row[i];
  for (int s = 0; s < NS; s++) hx[s * H + i] = v;
// ===== kMoeCombine
  // End of the MoE block for one token (reference Model::moe + routed_banks, then the inject of decode_step), fp16 ops:
  //   acc = sum_k fp16(y[k] * w[k])          (MLX column sum: from 0, in k order)
  //   SP:  acc = acc + fp16(spy * w_k)        when expert prm[0] (an FP16 routed expert) is idx[k] (skipped otherwise:
  //                                           the reference adds spy * 0)
  //   z = acc + fp16(sg * sh)                 (sg = sigmoid(shared_expert_gate x), sh = shared expert output)
  //   hx[s H + r] = h0[s H + r] + fp16(z * inj[s])   (hx may alias h0)
  // Grid (H, 1, 1).
  uint r = thread_position_in_grid.x;
  half acc = 0;
  for (int k = 0; k < KE; k++) {
    half p = y[k * H + r] * w[k];  // separate statements everywhere: no fma contraction
    acc = p + acc;
  }
  if (SP) {
    for (int k = 0; k < KE; k++) {
      if (idx[k] == prm[0]) {
        half p = spy[r] * w[k];
        acc = acc + p;
      }
    }
  }
  half ps = sg[0] * sh[r];
  half z = acc + ps;
  for (int s = 0; s < NS; s++) {
    half p = z * inj[s];
    hx[s * H + r] = h0[s * H + r] + p;
  }
// ===== kSwiglu
  // a[i] = silu(gu[i]) * gu[I + i] (fp16 ops), for the FP16 routed expert prm[0]; skipped unless it is among idx.
  // Grid (I, 1, 1).
  bool hit = false;
  for (int k = 0; k < 8; k++) hit = hit || (idx[k] == prm[0]);
  if (!hit) return;
  uint i = thread_position_in_grid.x;
  a[i] = q4_silu(gu[i]) * gu[I + i];
// ===== kBlockTopkR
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
// ===== kQ8RowsScatter
  // Stage 2: kernels/lmhead.metal kQ8Rows (exact INT8 rows, MLX qmv_fast arithmetic order) writing straight into the
  // logits (put_along_axis of the reference). Grid (((M + 7) / 8) * 256, 1, 1), threadgroup (256, 1, 1).
  constexpr uint G = K / 128;
  uint r = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  if (r >= M) return;
  uint row = uint(idx[r]);
  const device uint8_t* wl = (const device uint8_t*)(w + size_t(row) * (K / 4)) + lane * 8;
  const device half* xl = x + lane * 8;
  const device half* sl = s + size_t(row) * G + lane / 16;
  const device half* bl = b + size_t(row) * G + lane / 16;
  float result = 0.0f;
  for (uint k = 0; k < K; k += 256) {
    float sum = 0.0f, xt[8];
    for (uint i = 0; i < 8; ++i) { sum += xl[i]; xt[i] = xl[i]; }
    float accum = 0.0f;
    for (uint i = 0; i < 8; ++i) accum += xt[i] * wl[i];
    float sc = sl[0], bi = bl[0];
    result += sc * accum + sum * bi;
    wl += 256; xl += 256; sl += 2; bl += 2;
  }
  result = simd_sum(result);
  if (lane == 0) logits[row] = static_cast<half>(result);
// ===== kArgmax
  // greedy pick: first index of the maximum of V fp16 logits (MLX argmax), token = vmap[index].
  // Grid (1024, 1, 1), threadgroup (1024, 1, 1).
  threadgroup half bv[32];
  threadgroup int bix[32];
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  half v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = tid; i < V; i += 1024) {
    half c = logits[i];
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
    if (lane == 0) { out[0] = ix; out[1] = vmap[ix]; }
  }
// ===== kPleGate
  // PLE gate (reference Model::ple), one threadgroup of 512 per stream s:
  //   g = sum(f32(kn) * f32(qn)) over the stream (MLX row_reduce_looped: 4 values per thread from 0, simd sums)
  //   g = g / sqrt(H); g = sqrt(max(|g|, 1e-6)) * sign(g); gv[s H + i] = fp16(sigmoid(g) * f32(val[i]))   (float32)
  // sq[0] = sqrt(float(H)) as the reference computes it. Grid (NS * 512, 1, 1), threadgroup (512, 1, 1).
  threadgroup float shared_vals[32];
  threadgroup float gsh[1];
  uint s = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sgid = simdgroup_index_in_threadgroup;
  const device half* a = kn + s * H + lid * 4;
  const device half* c = qn + s * H + lid * 4;
  float t = 0;
  for (int i = 0; i < 4; i++) {
    float p = float(a[i]) * float(c[i]);
    t = p + t;
  }
  float total = 0;
  total = total + t;
  total = simd_sum(total);
  if (lane == 0) shared_vals[sgid] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float vals = lid < 16 ? shared_vals[lid] : 0;
  total = simd_sum(vals);
  if (lid == 0) {
    float g = total / sq[0];
    float m = metal::max(metal::abs(g), 1e-6f);
    g = metal::precise::sqrt(m) * q4_sign(g);
    gsh[0] = q4_sigmoid(g);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sgm = gsh[0];
  for (uint i = lid; i < H; i += 512) gv[s * H + i] = static_cast<half>(sgm * float(val[i]));
// ===== kPleConv
  // PLE short convolution + residual (reference Model::ple, ngram 3, kernel 4): with cin = [state (L = 9 rows), gvn],
  //   cv[c] = fp16(sum_j w[c, j] cin[3 j][c]) (float), out = gv + silu(cv), hx[c] = h0[c] + out (fp16 ops; hx may alias h0);
  //   new state = cin[1..10). Grid (HC, 1, 1).
  uint c = thread_position_in_grid.x;
  half r0 = st[c], r3 = st[3 * HC + c], r6 = st[6 * HC + c], r9 = gvn[c];
  float acc = float(cw[c * 4 + 0]) * float(r0);
  acc = acc + float(cw[c * 4 + 1]) * float(r3);
  acc = acc + float(cw[c * 4 + 2]) * float(r6);
  acc = acc + float(cw[c * 4 + 3]) * float(r9);
  half cv = static_cast<half>(acc);
  half o = gv[c] + q4_silu(cv);
  hx[c] = h0[c] + o;
  for (int i = 0; i < 8; i++) nst[i * HC + c] = st[(i + 1) * HC + c];
  nst[8 * HC + c] = r9;
// ===== kDeq8
  // MLX affine_dequantize<half, 128, 8>: out[i] = scale * u + bias in fp16 (FMA: the precompiled MLX kernel
  // contracts it when FMA is set). Grid (N * K, 1, 1).
  uint i = thread_position_in_grid.x;
  uint g = i / 128;
  half scale = s[g], bias = b[g];
  uint8_t d = ((const device uint8_t*)w)[i];
  out[i] = FMA ? fma(scale, half(d), bias) : scale * d + bias;
// ===== kQuant4
  // MLX affine_quantize<half, 128, 4> (quantized.h): 4 values per thread, a group of 128 per simdgroup.
  // Grid (N * K / 4, 1, 1), threadgroup (1024, 1, 1).
  constexpr float eps = 1e-7;
  constexpr float n_bins = 15;
  constexpr int values_per_reduce = 4;
  uint offset = thread_position_in_grid.x;
  uint in_index = offset * values_per_reduce;
  uint out_index = offset * 2;
  float w_thread[values_per_reduce];
  float w_min = 65504.0f;
  float w_max = -65504.0f;
  for (int i = 0; i < values_per_reduce; i++) {
    float val = w[in_index + i];
    w_thread[i] = val;
    w_min = min(w_min, val);
    w_max = max(w_max, val);
  }
  w_min = simd_min(w_min);
  w_max = simd_max(w_max);
  float scale = max((w_max - w_min) / n_bins, eps);
  bool side = abs(w_min) > abs(w_max);
  scale = side ? scale : -scale;
  float edge = side ? w_min : w_max;
  float q0 = round(edge / scale);
  bool at_zero = q0 == 0.0f;
  scale = at_zero ? scale : edge / q0;
  float bias = at_zero ? 0 : edge;
  uint gindex = in_index / 128;
  if (in_index % 128 == 0) {
    scales[gindex] = static_cast<half>(scale);
    biases[gindex] = static_cast<half>(bias);
  }
  uint8_t output = 0;
  for (int i = 0; i < values_per_reduce; i++) {
    uint8_t val = min(round((w_thread[i] - bias) / scale), n_bins);
    output |= val << (4 * (i % 2));
    if (i % 2 == 1) {
      ((device uint8_t*)q)[out_index + i / 2] = output;
      output = 0;
    }
  }
// ===== kPenTopk
  // Presence penalty, stage 1: kBlockTopkR over penalized keys. Word layout (engine/penalty.rs, PH = 16 header
  // words, FL = 16 flagged rows, W = ceil(V / 32)): P = as_type<float>(pen[0]); entry i of row m is penalized when
  // bit i of the bitmap pen[PH ...] is set (vocabulary-A indices generated so far in this response) or i == pen[1 + e]
  // for a bit e of row m's path mask AM (the verify inputs of the rows on row m's path: rows 1..m of a chain, the
  // ancestors of a tree row; decode: none). A penalized entry is ranked by fp16(float(approx) - P), the value
  // kPenArgmax writes for it, so the candidates are the per-block top TOPK of the penalized approximate logits.
  // P == 0: exactly kBlockTopkR. approx is not written.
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
// ===== kPenArgmax
  // Presence penalty, final values + greedy pick (kMtpArgmax with the penalty): for row m = threadgroup y, every
  // penalized entry i (as in kPenTopk) of logits[m VP ...] is replaced in place by fp16(float(logit) - P) (the exact
  // INT8 value for the stage-2 candidates, the 4-bit approximation elsewhere: the same shift as stage 1), then the first
  // index of the maximum is taken (MLX argmax): out[2 m] = index (vocabulary A), out[2 m + 1] = vmap[index].
  // P == 0: exactly kArgmax / kMtpArgmax (nothing written). With the allowed-token mask on (kPenTopk), every
  // disallowed entry is set to -inf in place (so the host's sampling never picks it either). The script-switch
  // penalty B (kPenTopk) adds to the shift of the Latin entries of the rows whose flag is set: fp16(float(logit) - s).
  // Every banned entry (kPenTopk) is set to -inf in place, as a disallowed one. The DRY entries of row m (kPenTopk)
  // add their amounts to the shift.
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
    } else if (P != 0.0f || SL || mine != 0u) {
      float s = 0.0f;
      if (P != 0.0f) {
        bool hit = ((pen[PH + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u;
        for (uint q = AM; q != 0u; q &= q - 1u) hit = hit || pen[1 + ctz(q)] == gi;
        if (hit) s = P;
      }
      if (SL && ((pen[PH + 2 + FL + 2 * W + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u) s += B;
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
