// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The OCR recognizer's language model (ERNIE-4.5 style, 18 layers, width 1024, 16 query / 2 key-value heads of 128):
// RMSNorm, rotary + cache write, causal attention (a tile form for prefill, a per-row form for decode), residual add,
// SwiGLU, argmax. The products are dense_matmul_prefill_nax (K and N multiples of 128, rows rounded up to 64).
//
// Layout (N rows, NP = N rounded up to 64):
//   h     float [NP][1024]       residual stream
//   x     half  [NP][1024]       RMSNorm output (rows >= N zero)
//   qkv   half  [NP][2560]       q (16 heads x 128) | k (2 x 128) | v (2 x 128)
//   q     half  [NP][2048]       q with the rotary applied
//   kc,vc half  [PAGES][2][128][128]    one layer's cache in pages of 128 positions; a row's key and value go to
//                                       the page ptab[seq * MAXPAGES + position / 128]
//   ptab int    [SEQS][MAXPAGES]        the page of each 128 positions of each sequence
//   rowinfo int [NP][2]          (sequence slot, cache position) of each row
//   attn  half  [NP][2048]

// ===== ocr_rms_norm
  // x[r] = h[first + r] / rms(h[first + r]) * g (eps 1e-5) as half for r < prm[0]; rows >= prm[0] are zero.
  // One threadgroup of 128 threads per row. prm = [N, first]; grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[4];
  if (r < prm[0]) {
    float v[8];
    float s = 0.0f;
    for (int i = 0; i < 8; i++) {
      v[i] = h[(prm[1] + r) * 1024 + t + 128 * i];
      s += v[i] * v[i];
    }
    s = simd_sum(s);
    if (thread_index_in_simdgroup == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = metal::precise::rsqrt((red[0] + red[1] + red[2] + red[3]) * (1.0f / 1024.0f) + 1e-5f);
    for (int i = 0; i < 8; i++) {
      const int c = t + 128 * i;
      x[r * 1024 + c] = half(v[i] * inv * float(g[c]));
    }
  } else {
    for (int i = 0; i < 8; i++) x[r * 1024 + t + 128 * i] = half(0.0f);
  }

// ===== ocr_qkv_rope_cache
  // Rotary (neox: values i and i + 64 of a head turn together) on q and k of the product qkv, the rotated q to q, k and
  // v to the cache at the row's (sequence, position): position P of slot S is in page ptab[S * prm[1] + P / 128] (128
  // positions of 128 values for each of the 2 heads). cs holds a row's 64 cosines then 64 sines (float). Rows >= prm[0]
  // give zero q. prm = [N, MAXPAGES]; grid (64 * 20, NP, 1) tg (64, 1, 1): 16 q heads, 2 k, 2 v.
  const int i = int(thread_position_in_grid.x) % 64, hd = int(thread_position_in_grid.x) / 64;
  const int r = int(thread_position_in_grid.y);
  if (r >= prm[0]) {
    if (hd < 16) {
      q[r * 2048 + hd * 128 + i] = half(0.0f);
      q[r * 2048 + hd * 128 + i + 64] = half(0.0f);
    }
    return;
  }
  const device half* row = qkv + r * 2560;
  if (hd >= 18) {
    const int kvh = hd - 18, col = 2304 + kvh * 128 + i;
    const int pos = rowinfo[2 * r + 1];
    const size_t o = ((size_t(ptab[rowinfo[2 * r] * prm[1] + (pos >> 7)]) * 2 + kvh) * 128 + (pos & 127)) * 128 + i;
    vc[o] = row[col];
    vc[o + 64] = row[col + 64];
    return;
  }
  const int col = hd < 16 ? hd * 128 + i : 2048 + (hd - 16) * 128 + i;
  const float c = cs[r * 128 + i], s = cs[r * 128 + 64 + i];
  const float a = float(row[col]), b = float(row[col + 64]);
  const half lo = half(a * c - b * s), hi = half(b * c + a * s);
  if (hd < 16) {
    q[r * 2048 + col] = lo;
    q[r * 2048 + col + 64] = hi;
  } else {
    const int pos = rowinfo[2 * r + 1];
    const size_t o = ((size_t(ptab[rowinfo[2 * r] * prm[1] + (pos >> 7)]) * 2 + (hd - 16)) * 128 + (pos & 127)) * 128 + i;
    kc[o] = lo;
    kc[o + 64] = hi;
  }

// ===== ocr_attention_prefill
  // Causal attention of N consecutive rows of one sequence (row r at cache position P + r, P = rowinfo[1], slot rowinfo[0])
  // over the cache's first P + N positions (paged as in ocr_qkv_rope_cache); GQA 8:1, head dim 128, scale 1/sqrt(128). Per simdgroup 8 queries, keys in
  // blocks of 8 with a running maximum and sum, scores never stored (as vision_attention_flash).
  // prm = [N, MAXPAGES]; grid (ceil(N / 32) * 128, 16, 1) tg (128, 1, 1)
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n = prm[0], head = int(threadgroup_position_in_grid.y);
  const int q0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * 8;
  if (q0 >= n) return;
  const int pos0 = rowinfo[1];
  threadgroup float st[4][64];
  threadgroup float dt[4][64];
  threadgroup float ot[4][64];
  threadgroup half pt[4][64];
  dt[sg][lane] = 0.0f;
  dt[sg][lane + 32] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const device half* qh = q + q0 * 2048 + head * 128;
  const device int* pages = ptab + rowinfo[0] * prm[1];
  simdgroup_half8x8 qm[16];
  simdgroup_float8x8 om[16];
  for (int j = 0; j < 16; j++) {
    simdgroup_load(qm[j], qh + 8 * j, 2048);
    om[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  const int row = int(lane) / 4, cg = int(lane) % 4;
  const int last = pos0 + min(q0 + row, n - 1);  // the newest key this lane's row may read
  const int nk = pos0 + min(q0 + 8, n);          // keys any row of the tile reads
  const float scale = 0.08838834764831845f;      // 1 / sqrt(128)
  float m = -1e30f, l = 0.0f;
  for (int kb = 0; kb < nk; kb += 8) {
    // a block of 8 keys is inside one page of 128
    const size_t blk = ((size_t(pages[kb >> 7]) * 2 + head / 8) * 128 + (kb & 127)) * 128;
    const device half* kh = kc + blk;
    const device half* vh = vc + blk;
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int j = 0; j < 16; j++) {
      simdgroup_half8x8 kt;
      simdgroup_load(kt, kh + 8 * j, 128, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, qm[j], kt, s);
    }
    simdgroup_store(s, st[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool ok0 = kb + cg * 2 <= last, ok1 = kb + cg * 2 + 1 <= last;
    const float s0 = ok0 ? st[sg][row * 8 + cg * 2] * scale : -1e30f;
    const float s1 = ok1 ? st[sg][row * 8 + cg * 2 + 1] * scale : -1e30f;
    float rm = metal::max(s0, s1);
    rm = metal::max(rm, simd_shuffle_xor(rm, 1));
    rm = metal::max(rm, simd_shuffle_xor(rm, 2));
    const float mn = metal::max(m, rm);
    const float alpha = metal::precise::exp(m - mn);
    const half p0 = half(ok0 ? metal::precise::exp(s0 - mn) : 0.0f);
    const half p1 = half(ok1 ? metal::precise::exp(s1 - mn) : 0.0f);
    l = l * alpha + float(p0) + float(p1);
    m = mn;
    pt[sg][row * 8 + cg * 2] = p0;
    pt[sg][row * 8 + cg * 2 + 1] = p1;
    if (cg == 0) dt[sg][row * 9] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_half8x8 pm;
    simdgroup_load(dm, dt[sg], 8);
    simdgroup_load(pm, pt[sg], 8);
    for (int j = 0; j < 16; j++) {
      simdgroup_float8x8 t;
      simdgroup_half8x8 vm;
      simdgroup_multiply(t, dm, om[j]);
      simdgroup_load(vm, vh + 8 * j, 128);
      simdgroup_multiply_accumulate(om[j], pm, vm, t);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  l += simd_shuffle_xor(l, 1);
  l += simd_shuffle_xor(l, 2);
  const float inv = 1.0f / l;
  for (int j = 0; j < 16; j++) {
    simdgroup_store(om[j], ot[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half* o = attn + (q0 + row) * 2048 + head * 128 + 8 * j + cg * 2;
    o[0] = half(ot[sg][row * 8 + cg * 2] * inv);
    o[1] = half(ot[sg][row * 8 + cg * 2 + 1] * inv);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

// ===== ocr_attention_decode
  // Attention of one row per (row, head), the keys split in S parts that run in different threadgroups (a decode step has
  // few rows, so one threadgroup per row and head left most of the GPU idle at long contexts): the row's cache position
  // P and slot from rowinfo, keys 0..P of the cache (paged). A threadgroup of 4 simdgroups takes the part
  // [z % S * c, (z % S + 1) * c), c = ceil((P + 1) / S), every 4th key per simdgroup (a lane holds 4 of the 128
  // values), running maximum and sum per simdgroup, merged at the end into this part's maximum pml[..][0], sum
  // pml[..][1] and unnormalised sum of values po (float); ocr_attention_merge joins the parts. Rows >= prm[0] do
  // nothing. prm = [N, MAXPAGES]; tparam S; grid (128, 16, NP * S) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.z) / S, part = int(threadgroup_position_in_grid.z) % S;
  const int head = int(threadgroup_position_in_grid.y);
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float mm[4], ll[4];
  threadgroup float oo[4][128];
  if (r >= prm[0]) return;
  const int pos = rowinfo[2 * r + 1];
  const int chunk = (pos + S) / S, k0 = part * chunk, k1 = min(pos + 1, k0 + chunk);
  const device int* pages = ptab + rowinfo[2 * r] * prm[1];
  float qv[4], o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < 4; c++) qv[c] = float(q[r * 2048 + head * 128 + lane * 4 + c]) * 0.08838834764831845f;
  float m = -1e30f, l = 0.0f;
  for (int k = k0 + int(sg); k < k1; k += 4) {
    const size_t at = ((size_t(pages[k >> 7]) * 2 + head / 8) * 128 + (k & 127)) * 128 + lane * 4;
    const device half* kr = kc + at;
    float d = 0.0f;
    for (int c = 0; c < 4; c++) d += qv[c] * float(kr[c]);
    d = simd_sum(d);
    const float mn = metal::max(m, d);
    const float alpha = metal::precise::exp(m - mn), p = metal::precise::exp(d - mn);
    l = l * alpha + p;
    const device half* vr = vc + at;
    for (int c = 0; c < 4; c++) o[c] = o[c] * alpha + p * float(vr[c]);
    m = mn;
  }
  if (lane == 0) {
    mm[sg] = m;
    ll[sg] = l;
  }
  for (int c = 0; c < 4; c++) oo[sg][lane * 4 + c] = o[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float top = metal::max(metal::max(mm[0], mm[1]), metal::max(mm[2], mm[3]));
    float den = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < 4; g++) {
      const float w = metal::precise::exp(mm[g] - top);
      den += w * ll[g];
      for (int c = 0; c < 4; c++) acc[c] += w * oo[g][lane * 4 + c];
    }
    const int at = (r * 16 + head) * S + part;
    if (lane == 0) {
      pml[2 * at] = top;
      pml[2 * at + 1] = den;
    }
    for (int c = 0; c < 4; c++) po[at * 128 + lane * 4 + c] = acc[c];
  }

// ===== ocr_attention_merge
  // The parts of ocr_attention_decode joined: attn[r][head] = sum of exp(m_s - M) o_s / sum of exp(m_s - M) l_s with
  // M the largest part maximum (a part without keys has l = 0 and drops out). Rows >= prm[0] give zeros. prm = [N];
  // tparam S; grid (128, 16, NP) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.z), head = int(threadgroup_position_in_grid.y);
  const int c = int(thread_position_in_threadgroup.x);
  if (r >= prm[0]) {
    attn[r * 2048 + head * 128 + c] = half(0.0f);
    return;
  }
  const int base = (r * 16 + head) * S;
  float top = -1e30f;
  for (int s = 0; s < S; s++) top = metal::max(top, pml[2 * (base + s)]);
  float den = 0.0f, acc = 0.0f;
  for (int s = 0; s < S; s++) {
    const float w = metal::precise::exp(pml[2 * (base + s)] - top);
    den += w * pml[2 * (base + s) + 1];
    acc += w * po[(base + s) * 128 + c];
  }
  attn[r * 2048 + head * 128 + c] = half(acc / den);

// ===== ocr_residual_add
  // h += y for rows < prm[0] (y: a product's output, row stride 1024). prm = [N]; grid (1024, N, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) h[r * 1024 + c] += float(y[r * 1024 + c]);

// ===== ocr_swiglu
  // x[r] = silu(gu[r][0..3072]) * gu[r][3072..6144] as half for rows < prm[0]. prm = [N]; grid (3072, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  float v = 0.0f;
  if (r < prm[0]) {
    const float a = float(gu[r * 6144 + c]);
    v = a / (1.0f + metal::precise::exp(-a)) * float(gu[r * 6144 + 3072 + c]);
  }
  x[r * 3072 + c] = half(v);

// ===== ocr_head_argmax
  // The index of the largest of the 103,424 logits of each row (the first of equal ones) and the value. One
  // threadgroup of 1024 threads per row. prm = [N]; grid (1024, N, 1) tg (1024, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  threadgroup float bv[32];
  threadgroup int bi[32];
  float best = -1e30f;
  int idx = 0;
  for (int i = t; i < 103424; i += 1024) {
    const float v = float(logits[size_t(r) * 103424 + i]);
    if (v > best) {
      best = v;
      idx = i;
    }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(best, off);
    const int oi = simd_shuffle_down(idx, off);
    if (ov > best || (ov == best && oi < idx)) {
      best = ov;
      idx = oi;
    }
  }
  if (thread_index_in_simdgroup == 0) {
    bv[simdgroup_index_in_threadgroup] = best;
    bi[simdgroup_index_in_threadgroup] = idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float b = bv[0];
    int bx = bi[0];
    for (int g = 1; g < 32; g++) {
      if (bv[g] > b || (bv[g] == b && bi[g] < bx)) {
        b = bv[g];
        bx = bi[g];
      }
    }
    tok[2 * r] = uint(bx);
    tok[2 * r + 1] = as_type<uint>(b);
  }

// ===== ocr_matmul_rows
  // y[r][n] = sum over k of x[r][k] * w[n][k] for the first R rows (a decode step's few rows: the weights are read once
  // and not through a 64-row matrix tile). K a multiple of 256, N a multiple of 16; x rows are K halves apart, y rows N.
  // 4 simdgroups per threadgroup, each 4 columns; a lane takes 8 of every 256 values of K.
  // grid (N / 16 * 128, 1, 1) tg (128, 1, 1)
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * 4;
  float acc[4][R];
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) acc[c][r] = 0.0f;
  for (int k = int(lane) * 8; k < K; k += 256) {
    half4 xa[R], xb[R];
    for (int r = 0; r < R; r++) {
      xa[r] = *(const device half4*)(x + r * K + k);
      xb[r] = *(const device half4*)(x + r * K + k + 4);
    }
    for (int c = 0; c < 4; c++) {
      const device half* wr = w + size_t(n0 + c) * K + k;
      const float4 wa = float4(*(const device half4*)wr), wb = float4(*(const device half4*)(wr + 4));
      for (int r = 0; r < R; r++) acc[c][r] += dot(wa, float4(xa[r])) + dot(wb, float4(xb[r]));
    }
  }
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) {
      const float s = simd_sum(acc[c][r]);
      if (lane == 0) y[r * N + n0 + c] = half(s);
    }

// ===== ocr_matmul_rows_int8
  // ocr_matmul_rows with 8-bit weights: w[n][k] = half(q[n][k] * s[n][k / 128] + b[n][k / 128]) (affine, groups of 128 along
  // K; q U8 [N][K], s and b F16 [N][K / 128]). The weight values are the ones ocr_dequant_int8 writes.
  // grid (N / 16 * 128, 1, 1) tg (128, 1, 1)
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * 4;
  float acc[4][R];
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) acc[c][r] = 0.0f;
  for (int k = int(lane) * 8; k < K; k += 256) {
    half4 xa[R], xb[R];
    for (int r = 0; r < R; r++) {
      xa[r] = *(const device half4*)(x + r * K + k);
      xb[r] = *(const device half4*)(x + r * K + k + 4);
    }
    for (int c = 0; c < 4; c++) {
      const size_t row = size_t(n0 + c);
      const float sc = float(s[row * (K / 128) + k / 128]), bi = float(b[row * (K / 128) + k / 128]);
      const device uchar4* wr = (const device uchar4*)(w + row * K + k);
      const float4 wa = float4(half4(fma(float4(wr[0]), sc, bi))), wb = float4(half4(fma(float4(wr[1]), sc, bi)));
      for (int r = 0; r < R; r++) acc[c][r] += dot(wa, float4(xa[r])) + dot(wb, float4(xb[r]));
    }
  }
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) {
      const float v = simd_sum(acc[c][r]);
      if (lane == 0) y[r * N + n0 + c] = half(v);
    }

// ===== ocr_dequant_int8
  // The FP16 matrix of an 8-bit one (for the products of a prefill, which read the weights through matrix tiles): thread
  // (i, n) writes the 8 values k = 8 i .. 8 i + 7 of row n. grid (K / 8, N, 1)
  const int k = int(thread_position_in_grid.x) * 8;
  const size_t row = size_t(thread_position_in_grid.y);
  const float sc = float(s[row * (K / 128) + k / 128]), bi = float(b[row * (K / 128) + k / 128]);
  const device uchar4* wr = (const device uchar4*)(q + row * K + k);
  device half4* o = (device half4*)(w + row * K + k);
  o[0] = half4(fma(float4(wr[0]), sc, bi));
  o[1] = half4(fma(float4(wr[1]), sc, bi));

// ===== ocr_matmul_int8_prefill_nax
  // y[M, N] = x[M, K] W^T with 8-bit weights (q U8 [N][K], s and b F16 [N][K / 128], w = half(q s + b) as ocr_dequant_int8):
  // the staged NAX product of dense_matmul_staged_prefill_nax (the weight tile of 64 columns x 64 of K dequantized into
  // threadgroup memory by the loader, double-buffered), so no FP16 copy of the matrix is made. BM rows per threadgroup in
  // WM simdgroups; N a multiple of 64, K a multiple of 128; prm int [1] = M.
  // grid (N / 64 * WM * 32, ceil(M / BM), 1) tg (WM * 32, 1, 1)
  threadgroup half Ws[2 * 64 * (64 + 8)];
  pf_mm_t_nax_staged<K, N, BM, 64, 64, BM / WM, true>(w, s, b, x, y, Ws, prm[0], threadgroup_position_in_grid,
                                                       simdgroup_index_in_threadgroup, thread_index_in_simdgroup);

// ===== ocr_lm_rotate_quant
  // The input of a product of the 8-bit x 8-bit language model (`--lm-int8x8`): each block of 128 values of a row is
  // rotated, v' = H (sign * v) / sqrt(128) (H the Hadamard matrix, sign[k] = -1 where bit 13 of the hash of k is set, the
  // same signs as the weights' rotation in ocr/q8.rs), which spreads the row's few large values over the block; then the
  // row is quantized to int8 with one scale sx = max |v'| / 127 (round to nearest even). xr is the rotated row as half
  // (a decode step's few rows use it unquantized), xq the int8 row, sx its scale (0 for a row of zeros). One threadgroup
  // of 4 simdgroups per row, a simdgroup takes a block at a time, a lane 4 values. K a multiple of 512.
  // grid (128, rows, 1) tg (128, 1, 1)
  const int r = int(threadgroup_position_in_grid.y);
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float red[4];
  const device half* xp = x + size_t(r) * K;
  constexpr int PER = K / 512;
  float v[PER][4];
  float top = 0.0f;
  for (int j = 0; j < PER; j++) {
    const int k0 = (j * 4 + int(sg)) * 128 + int(lane) * 4;
    for (int c = 0; c < 4; c++) {
      uint hh = uint(k0 + c) * 2654435761u;
      hh ^= hh >> 15;
      hh *= 2246822519u;
      const float t = float(xp[k0 + c]);
      v[j][c] = (hh & 0x2000u) ? -t : t;
    }
    const float a0 = v[j][0] + v[j][1], a1 = v[j][0] - v[j][1], a2 = v[j][2] + v[j][3], a3 = v[j][2] - v[j][3];
    v[j][0] = a0 + a2;
    v[j][2] = a0 - a2;
    v[j][1] = a1 + a3;
    v[j][3] = a1 - a3;
    for (ushort m = 1; m < 32; m <<= 1) {
      const bool hi = (lane & m) != 0;
      for (int c = 0; c < 4; c++) {
        const float o = simd_shuffle_xor(v[j][c], m);
        v[j][c] = hi ? o - v[j][c] : v[j][c] + o;
      }
    }
    for (int c = 0; c < 4; c++) {
      v[j][c] *= 0.08838834764831845f;
      top = metal::max(top, metal::abs(v[j][c]));
    }
  }
  top = simd_max(top);
  if (lane == 0) red[sg] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  top = metal::max(metal::max(red[0], red[1]), metal::max(red[2], red[3]));
  const float inv = top > 0.0f ? 127.0f / top : 0.0f;
  if (sg == 0 && lane == 0) sx[r] = top / 127.0f;
  for (int j = 0; j < PER; j++) {
    const int k0 = (j * 4 + int(sg)) * 128 + int(lane) * 4;
    char4 q;
    for (int c = 0; c < 4; c++) q[c] = char(metal::clamp(metal::rint(v[j][c] * inv), -127.0f, 127.0f));
    *(device char4*)(xq + size_t(r) * K + k0) = q;
    *(device half4*)(xr + size_t(r) * K + k0) = half4(float4(v[j][0], v[j][1], v[j][2], v[j][3]));
  }

// ===== ocr_lm_matmul_rows_q8
  // y[r][n] = sw[n] * sum over k of xr[r][k] * w[n][k] for the first R rows, w int8 [N][K] (rotated, one scale sw per output
  // channel) and xr the rotated input rows as half (ocr_lm_rotate_quant): a decode step's few rows, the weights read once.
  // K a multiple of 256, N a multiple of 16. grid (N / 16 * 128, 1, 1) tg (128, 1, 1)
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * 4;
  float acc[4][R];
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) acc[c][r] = 0.0f;
  for (int k = int(lane) * 8; k < K; k += 256) {
    half4 xa[R], xb[R];
    for (int r = 0; r < R; r++) {
      xa[r] = *(const device half4*)(x + r * K + k);
      xb[r] = *(const device half4*)(x + r * K + k + 4);
    }
    for (int c = 0; c < 4; c++) {
      const device char4* wr = (const device char4*)(w + size_t(n0 + c) * K + k);
      const float4 wa = float4(wr[0]), wb = float4(wr[1]);
      for (int r = 0; r < R; r++) acc[c][r] += dot(wa, float4(xa[r])) + dot(wb, float4(xb[r]));
    }
  }
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < R; r++) {
      const float t = simd_sum(acc[c][r]);
      if (lane == 0) y[r * N + n0 + c] = half(t * sw[n0 + c]);
    }

// ===== ocr_lm_matmul_q8_prefill_nax
  // y[M, N] = sx[m] sw[n] sum over k of xq[m][k] w[n][k] with int8 xq [M][K] (ocr_lm_rotate_quant) and w [N][K]: one
  // matmul2d tile of TM rows x 32 columns per simdgroup on the matrix units, int8 x int8 with exact int32 sums, both
  // operands straight from device memory, K in blocks of 64 (as dense_matmul_prefill_nax). K and N multiples of 128; xq,
  // sx and y hold the rows rounded up to TM. grid (N / 128 * 128, ceil(M / TM), 1) tg (128, 1, 1)
  using E = metal::dextents<int32_t, 2>;
  using S = metal::array<int32_t, 2>;
  using Tn = metal::tensor<device int8_t, E, metal::tensor_inline>;
  const int mo = int(threadgroup_position_in_grid.y) * TM, no = (int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup)) * 32;
  Tn a((device int8_t*)xq + size_t(mo) * K, E(K, TM), S{1, K}), b((device int8_t*)w + size_t(no) * K, E(K, 32), S{1, K});
  constexpr auto d = mpp::tensor_ops::matmul2d_descriptor(
      TM, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;
  using A = decltype(a.template slice<64, TM>(0, 0));
  using B = decltype(b.template slice<64, 32>(0, 0));
  auto c = op.template get_destination_cooperative_tensor<A, B, int32_t>();
  for (uint16_t i = 0; i < c.get_capacity(); i++) c[i] = 0;
  for (int k = 0; k < K; k += 64) {
    auto s = a.template slice<64, TM>(k, 0);
    auto t = b.template slice<64, 32>(k, 0);
    op.run(s, t, c);
  }
  device half* o = y + size_t(mo) * N + no;
  for (uint16_t i = 0; i < c.get_capacity(); i++)
    if (c.is_valid_element(i)) {
      auto q = c.get_multidimensional_index(i);
      o[size_t(q[1]) * N + q[0]] = half(float(c[i]) * sx[mo + q[1]] * sw[no + q[0]]);
    }

// ===== ocr_lm_copy_rows
  // dst[r][k] = src[r][k] for r < prm[0] (rows of K halves): keeps a product's input for the tests. grid (K, rows, 1)
  const int k = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  if (r < prm[0]) dst[r * K + k] = src[r * K + k];
