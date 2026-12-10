// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Trellis expert kernels. Expert weights are stored as k-bit bitshift-trellis codes (k = 4, 6, 3 or 2: store formats 2,
// 3, 5, 6) decoded on the fly. kGroupedNax2 multiplies with the MLX NAX tiles of nax.metal (MIT,
// Apple).
//
//   kHeader       mul1 / trellis_state helpers (state -> fp16 value)
//   kLib          mul1_pair, seg_dot: decode + dot product of one 128-value segment
//   kExpA, kExpB  fused routed experts of one decode token (gate/up + swiglu, then down)
//   kVExpA, kVExpB  the same for a 2-row verify pass, one weight decode per distinct expert
//   kGroupedNax2  prefill: grouped trellis GEMM on the neural accelerators (Y^T = W X^T per expert tile)
//   kRouterTopK   decode router: softmax over the expert logits, top-k, renormalised
//
// Kernel sections: each `// ===== kName` line starts the body of constant kName (the text up to the next marker,
// byte for byte; see build.rs). Nothing between two markers may be edited without changing that kernel.
// ===== kHeader

inline float mul1(uint s) {
  // fp16(fp32((1024 + bytesum(s * 0x83DCD12D)) * h(0x1EEE) + h(0xC931))): bit-exact with the encoder's table
  uint x = s * 0x83DCD12Du;
  uint b = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
  const float a = float(as_type<half>(ushort(0x1EEE)));
  const float c = float(as_type<half>(ushort(0xC931)));
  return float(half((1024.0f + float(b)) * a + c));
}
inline uint trellis_state(const device uint* row, uint S, uint s, uint t) {
  uint w = t >> 3, sh = (t & 7) * 4;
  uint lo = row[w * 4 * S + s];        // rows4: row points at [r/4][0][r%4][0]
  uint hi = row[(w + 1) * 4 * S + s];
  uint v = sh ? ((lo >> sh) | (hi << (32 - sh))) : lo;
  return v & 0xFFFF;
}
// ===== kLib

inline half2 mul1_pair(uint st0, uint st1) {
  uint x0 = st0 * 0x83DCD12Du, x1 = st1 * 0x83DCD12Du;
  uint b0 = (((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;
  uint b1 = (((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;
  half2 hv = half2(as_type<half>(ushort(b0 | 0x6400u)), as_type<half>(ushort(b1 | 0x6400u)));
  return fma(hv, half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}
// 16-bit trellis state at bit `o` (compile-time constant after unrolling) of the word window wv[]
inline uint trellis_win(const thread uint* wv, uint o) {
  uint w = o >> 5, sh = o & 31;
  uint v = wv[w] >> sh;
  if (sh > 16) v |= wv[w + 1] << (32 - sh);
  return v & 0xFFFFu;
}
// dot of one 128-value K-bit segment (word stride S, NW words) with xs (64 half2), MLX-free trellis arithmetic:
// per block of 8 values an fp16 accumulator, then summed into float in block order. The stream is walked in groups of
// whole words (K = 4: 1 word = 1 block; K = 6: 3 words = 2 blocks; K = 3: 3 words = 4 blocks; K = 2: 1 word = 2 blocks)
// so every shift inside a group is constant.
template <uint K, uint NW, uint S, typename P>   // P: device or constant pointer (MLX puts tiny inputs in constant)
inline float seg_dot(P W, const threadgroup half2* xs) {
  constexpr uint GB = K % 4 == 0 ? 1 : K % 2 == 0 ? 2 : 4;   // blocks per group
  constexpr uint WPG = K * 8 * GB / 32;        // words per group
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = wi < NW ? W[wi * S] : 0u;
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a2 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint o = K * (bb * 8 + 2 * j);
        a2 = fma(mul1_pair(trellis_win(wv, o), trellis_win(wv, o + K)), xs[(g * GB + bb) * 4 + j], a2);
      }
      acc += float(a2.x) + float(a2.y);
    }
    wv[0] = wv[WPG];
  }
  return acc;
}

// seg_dot for exactly two input vectors (x0 at xs, x1 at xs + XST) sharing one decode; both always computed (no
// predicates: the caller ignores an absent row). Each vector's arithmetic is exactly seg_dot's.
template <uint K, uint NW, uint S, typename P>
inline float2 seg_dot2(P W, const threadgroup half2* xs, uint XST) {
  constexpr uint GB = K % 4 == 0 ? 1 : K % 2 == 0 ? 2 : 4;
  constexpr uint WPG = K * 8 * GB / 32;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc0 = 0.0f, acc1 = 0.0f;
  const threadgroup half2* xs1 = xs + XST;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = wi < NW ? W[wi * S] : 0u;
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a0 = half2(0.0h), a1 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint o = K * (bb * 8 + 2 * j);
        half2 v = mul1_pair(trellis_win(wv, o), trellis_win(wv, o + K));
        uint xi = (g * GB + bb) * 4 + j;
        a0 = fma(v, xs[xi], a0);
        a1 = fma(v, xs1[xi], a1);
      }
      acc0 += float(a0.x) + float(a0.y);
      acc1 += float(a1.x) + float(a1.y);
    }
    wv[0] = wv[WPG];
  }
  return float2(acc0, acc1);
}

// seg_dot for NM input vectors (vector m at xs + m XST) sharing one decode; each vector's arithmetic is exactly
// seg_dot's (merged decode passes: one decode per distinct expert for the rows that picked it).
template <uint K, uint NW, uint S, uint NM, typename P>
inline float4 seg_dotm(P W, const threadgroup half2* xs, uint XST) {
  constexpr uint GB = K % 4 == 0 ? 1 : K % 2 == 0 ? 2 : 4;
  constexpr uint WPG = K * 8 * GB / 32;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc[NM];
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) acc[m] = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = wi < NW ? W[wi * S] : 0u;
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a[NM];
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) a[m] = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint o = K * (bb * 8 + 2 * j);
        half2 v = mul1_pair(trellis_win(wv, o), trellis_win(wv, o + K));
        uint xi = (g * GB + bb) * 4 + j;
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < NM; ++m) a[m] = fma(v, xs[m * XST + xi], a[m]);
      }
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) acc[m] += float(a[m].x) + float(a[m].y);
    }
    wv[0] = wv[WPG];
  }
  float4 r = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) r[m] = acc[m];
  return r;
}
// seg_dotm for a runtime count nm (1..4)
template <uint K, uint NW, uint S, typename P>
inline float4 seg_dotn(P W, const threadgroup half2* xs, uint XST, uint nm) {
  switch (nm) {
    case 1: return float4(seg_dot<K, NW, S>(W, xs), 0.0f, 0.0f, 0.0f);
    case 2: return seg_dotm<K, NW, S, 2>(W, xs, XST);
    case 3: return seg_dotm<K, NW, S, 3>(W, xs, XST);
    default: return seg_dotm<K, NW, S, 4>(W, xs, XST);
  }
}
// ===== kExpA

  constexpr uint I = 512;
  constexpr uint SEG = 65;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const uint XO = (k / XDIV) * 2048;   // input row of this pair (decode: XDIV = K -> row 0)
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e], qs = qslot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + sg * RP;
  threadgroup half2 xs[16 * SEG];
  if (tr) {
    for (uint i = tid; i < 1024; i += 256) xs[(i / 64) * SEG + i % 64] = half2(xh[XO + 2 * i], xh[XO + 2 * i + 1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float vg = 0.0f, vu = 0.0f;
    if (tr) {
      uint s = lane % 16, which = lane / 16;
      uint row = which * I + rp;
      float acc;
      // rows4 layout: word w of segment s of row r at [r / 4][w][r % 4][s]; word stride 4 * 16
      if (ts >= 0) acc = seg_dot<4, 17, 64>(gv + size_t(ts) * 1024 * 17 * 16 + (size_t(row >> 2) * 17 * 4 + (row & 3)) * 16 + s, xs + s * SEG) * gs[size_t(ts) * 1024 + row];
      else if (t3 >= 0) acc = seg_dot<6, 25, 64>(gv3 + size_t(t3) * 1024 * 25 * 16 + (size_t(row >> 2) * 25 * 4 + (row & 3)) * 16 + s, xs + s * SEG) * gs3[size_t(t3) * 1024 + row];
      else if (t5 >= 0) acc = seg_dot<3, 13, 64>(gv5 + size_t(t5) * 1024 * 13 * 16 + (size_t(row >> 2) * 13 * 4 + (row & 3)) * 16 + s, xs + s * SEG) * gs5[size_t(t5) * 1024 + row];
      else acc = seg_dot<2, 9, 64>(gv6 + size_t(t6) * 1024 * 9 * 16 + (size_t(row >> 2) * 9 * 4 + (row & 3)) * 16 + s, xs + s * SEG) * gs6[size_t(t6) * 1024 + row];
      for (uint o = 8; o > 0; o >>= 1) acc += simd_shuffle_xor(acc, o);
      vg = simd_shuffle(acc, 0);
      vu = simd_shuffle(acc, 16);
    } else if (HAS_Q8 && qs >= 0) {
      const device half4* x4 = (const device half4*)(x + XO);
      for (uint which = 0; which < 2; ++which) {
        uint row = which * I + rp;
        auto W = qw + (size_t(qs) * 1024 + row) * 512;
        auto S_ = qsc + (size_t(qs) * 1024 + row) * 16;
        auto B_ = qb + (size_t(qs) * 1024 + row) * 16;
        float acc = 0.0f;
        for (uint j = 0; j < 16; ++j) {
          uint u = W[j * 32 + lane];
          float4 xv = float4(x4[j * 32 + lane]);
          float d = float(u & 0xFFu) * xv.x + float((u >> 8) & 0xFFu) * xv.y + float((u >> 16) & 0xFFu) * xv.z + float(u >> 24) * xv.w;
          acc += float(S_[j]) * d + float(B_[j]) * (xv.x + xv.y + xv.z + xv.w);
        }
        acc = simd_sum(acc);
        if (which == 0) vg = acc; else vu = acc;
      }
    }
    if (lane == 0) {
      half g = half(vg), u = half(vu);
      half sgm = half(1.0f / (1.0f + exp(-float(g))));
      half sl = half(float(g) * float(sgm));
      h[k * I + rp] = (tr || qs >= 0) ? half(float(sl) * float(u)) : half(0.0h);
    }
  }
// ===== kExpB

  constexpr uint I = 512, H = 2048;
  constexpr uint SEG = 65;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e], qs = qslot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  threadgroup float fv[I];
  threadgroup half2 hs[4 * SEG];
  threadgroup half hq[I];
  for (uint i = tid; i < I; i += 256) fv[i] = float(h[k * I + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tr) {
    for (uint i = tid; i < I; i += 256) fv[i] = float(half(fv[i] * float(sdn[i])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1; len < I; len <<= 1) {
      uint i = (tid / len) * (2 * len) + tid % len;
      float a = fv[i], b = fv[i + len];
      fv[i] = a + b; fv[i + len] = a - b;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < I / 2; i += 256) hs[(i / 64) * SEG + i % 64] = half2(half(fv[2 * i]), half(fv[2 * i + 1]));
  } else {
    for (uint i = tid; i < I; i += 256) hq[i] = half(fv[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tr) {
    for (uint pass = 0; pass < RB; ++pass) {
      uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
      uint r = g / 4, s = g % 4;
      float acc;
      if (ts >= 0) acc = seg_dot<4, 17, 16>(dv + size_t(ts) * H * 17 * 4 + (size_t(r >> 2) * 17 * 4 + (r & 3)) * 4 + s, hs + s * SEG);
      else if (t3 >= 0) acc = seg_dot<6, 25, 16>(dv3 + size_t(t3) * H * 25 * 4 + (size_t(r >> 2) * 25 * 4 + (r & 3)) * 4 + s, hs + s * SEG);
      else if (t5 >= 0) acc = seg_dot<3, 13, 16>(dv5 + size_t(t5) * H * 13 * 4 + (size_t(r >> 2) * 13 * 4 + (r & 3)) * 4 + s, hs + s * SEG);
      else acc = seg_dot<2, 9, 16>(dv6 + size_t(t6) * H * 9 * 4 + (size_t(r >> 2) * 9 * 4 + (r & 3)) * 4 + s, hs + s * SEG);
      acc += simd_shuffle_xor(acc, 2);
      acc += simd_shuffle_xor(acc, 1);
      float scl = ts >= 0 ? ds[size_t(ts) * H + r] : t3 >= 0 ? ds3[size_t(t3) * H + r] : t5 >= 0 ? ds5[size_t(t5) * H + r] : ds6[size_t(t6) * H + r];
      if (s == 0) y[k * H + r] = half(acc * scl);
    }
  } else {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      float acc = 0.0f;
      if (HAS_Q8 && qs >= 0) {
        auto W = qdw + (size_t(qs) * H + r) * 128;
        auto S_ = qds + (size_t(qs) * H + r) * 4;
        auto B_ = qdb + (size_t(qs) * H + r) * 4;
        for (uint j = 0; j < 4; ++j) {
          uint u = W[j * 32 + lane];
          uint c = (j * 32 + lane) * 4;
          float x0 = float(hq[c]), x1 = float(hq[c + 1]), x2 = float(hq[c + 2]), x3 = float(hq[c + 3]);
          float d = float(u & 0xFFu) * x0 + float((u >> 8) & 0xFFu) * x1 + float((u >> 16) & 0xFFu) * x2 + float(u >> 24) * x3;
          acc += float(S_[j]) * d + float(B_[j]) * (x0 + x1 + x2 + x3);
        }
        acc = simd_sum(acc);
      }
      if (lane == 0) y[k * H + r] = half(acc);
    }
  }
// ===== kVExpA
  // Verify pass of 2 rows, routed experts gate/up + swiglu for the 16 (row, expert) pairs p = row * 8 + k: the
  // threadgroups of the first pair of each distinct expert decode its weights once for both rows when both rows picked
  // it (seg_dot2; the other row's pair threadgroups exit), else for the one row. Per row bit-identical with kExpA
  // (trellis experts; other experts give h = 0 as kExpA without HAS_Q8). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 16, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512;
  constexpr uint SEG = 65;
  const uint p = threadgroup_position_in_grid.y;
  const int e = idx[p];
  // pair of the same expert in row 1 (only looked for from row 0; row 1's pair exits when row 0 has the expert)
  int p1 = -1;
  if (p < 8) {
    for (uint k = 0; k < 8; ++k) if (idx[8 + k] == e) p1 = int(8 + k);
  } else {
    for (uint k = 0; k < 8; ++k) if (idx[k] == e) return;
  }
  const bool two = p1 >= 0;
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + sg * RP;
  threadgroup half2 xs[2 * 16 * SEG];
  if (tr) {
    const uint XO = (p / 8) * 2048;
    for (uint i = tid; i < 1024; i += 256) xs[(i / 64) * SEG + i % 64] = half2(xh[XO + 2 * i], xh[XO + 2 * i + 1]);
    if (two) {
      for (uint i = tid; i < 1024; i += 256) xs[16 * SEG + (i / 64) * SEG + i % 64] = half2(xh[2048 + 2 * i], xh[2048 + 2 * i + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float2 vg = 0.0f, vu = 0.0f;
    if (tr) {
      uint s = lane % 16, which = lane / 16;
      uint row = which * I + rp;
      float2 acc;
      float scl;
      if (ts >= 0) {
        auto W = gv + size_t(ts) * 1024 * 17 * 16 + (size_t(row >> 2) * 17 * 4 + (row & 3)) * 16 + s;
        if (two) acc = seg_dot2<4, 17, 64>(W, xs + s * SEG, 16 * SEG);
        else acc = float2(seg_dot<4, 17, 64>(W, xs + s * SEG), 0.0f);
        scl = gs[size_t(ts) * 1024 + row];
      } else if (t3 >= 0) {
        auto W = gv3 + size_t(t3) * 1024 * 25 * 16 + (size_t(row >> 2) * 25 * 4 + (row & 3)) * 16 + s;
        if (two) acc = seg_dot2<6, 25, 64>(W, xs + s * SEG, 16 * SEG);
        else acc = float2(seg_dot<6, 25, 64>(W, xs + s * SEG), 0.0f);
        scl = gs3[size_t(t3) * 1024 + row];
      } else if (t5 >= 0) {
        auto W = gv5 + size_t(t5) * 1024 * 13 * 16 + (size_t(row >> 2) * 13 * 4 + (row & 3)) * 16 + s;
        if (two) acc = seg_dot2<3, 13, 64>(W, xs + s * SEG, 16 * SEG);
        else acc = float2(seg_dot<3, 13, 64>(W, xs + s * SEG), 0.0f);
        scl = gs5[size_t(t5) * 1024 + row];
      } else {
        auto W = gv6 + size_t(t6) * 1024 * 9 * 16 + (size_t(row >> 2) * 9 * 4 + (row & 3)) * 16 + s;
        if (two) acc = seg_dot2<2, 9, 64>(W, xs + s * SEG, 16 * SEG);
        else acc = float2(seg_dot<2, 9, 64>(W, xs + s * SEG), 0.0f);
        scl = gs6[size_t(t6) * 1024 + row];
      }
      float a0 = acc.x * scl, a1 = acc.y * scl;
      for (uint o = 8; o > 0; o >>= 1) {
        a0 += simd_shuffle_xor(a0, o);
        a1 += simd_shuffle_xor(a1, o);
      }
      vg = float2(simd_shuffle(a0, 0), simd_shuffle(a1, 0));
      vu = float2(simd_shuffle(a0, 16), simd_shuffle(a1, 16));
    }
    if (lane == 0) {
      for (uint m = 0; m < (two ? 2u : 1u); ++m) {
        half g = half(vg[m]), u = half(vu[m]);
        half sgm = half(1.0f / (1.0f + exp(-float(g))));
        half sl = half(float(g) * float(sgm));
        h[(m == 0 ? p : uint(p1)) * I + rp] = tr ? half(float(sl) * float(u)) : half(0.0h);
      }
    }
  }
// ===== kVExpB
  // Verify pass of 2 rows, routed experts down for the 16 pairs, one weight decode per distinct expert for both rows
  // when both picked it (see kVExpA). Per row bit-identical with kExpB (trellis experts; others give y = 0).
  // Grid ((2048 * 4 / (256 * RB)) * 256, 16, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512, H = 2048;
  constexpr uint SEG = 65;
  const uint p = threadgroup_position_in_grid.y;
  const int e = idx[p];
  int p1 = -1;
  if (p < 8) {
    for (uint k = 0; k < 8; ++k) if (idx[8 + k] == e) p1 = int(8 + k);
  } else {
    for (uint k = 0; k < 8; ++k) if (idx[k] == e) return;
  }
  const bool two = p1 >= 0;
  const uint nm = two ? 2 : 1;
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      if (lane == 0) for (uint m = 0; m < nm; ++m) y[(m == 0 ? p : uint(p1)) * H + r] = half(0.0h);
    }
    return;
  }
  threadgroup float fv[I];
  threadgroup half2 hs[2 * 4 * SEG];
  for (uint m = 0; m < nm; ++m) {
    const uint pm = m == 0 ? p : uint(p1);
    for (uint i = tid; i < I; i += 256) fv[i] = float(h[pm * I + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < I; i += 256) fv[i] = float(half(fv[i] * float(sdn[i])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1; len < I; len <<= 1) {
      uint i = (tid / len) * (2 * len) + tid % len;
      float a = fv[i], b = fv[i + len];
      fv[i] = a + b; fv[i + len] = a - b;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < I / 2; i += 256) hs[m * 4 * SEG + (i / 64) * SEG + i % 64] = half2(half(fv[2 * i]), half(fv[2 * i + 1]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
    uint r = g / 4, s = g % 4;
    float2 acc;
    if (ts >= 0) {
      auto W = dv + size_t(ts) * H * 17 * 4 + (size_t(r >> 2) * 17 * 4 + (r & 3)) * 4 + s;
      acc = two ? seg_dot2<4, 17, 16>(W, hs + s * SEG, 4 * SEG) : float2(seg_dot<4, 17, 16>(W, hs + s * SEG), 0.0f);
    } else if (t3 >= 0) {
      auto W = dv3 + size_t(t3) * H * 25 * 4 + (size_t(r >> 2) * 25 * 4 + (r & 3)) * 4 + s;
      acc = two ? seg_dot2<6, 25, 16>(W, hs + s * SEG, 4 * SEG) : float2(seg_dot<6, 25, 16>(W, hs + s * SEG), 0.0f);
    } else if (t5 >= 0) {
      auto W = dv5 + size_t(t5) * H * 13 * 4 + (size_t(r >> 2) * 13 * 4 + (r & 3)) * 4 + s;
      acc = two ? seg_dot2<3, 13, 16>(W, hs + s * SEG, 4 * SEG) : float2(seg_dot<3, 13, 16>(W, hs + s * SEG), 0.0f);
    } else {
      auto W = dv6 + size_t(t6) * H * 9 * 4 + (size_t(r >> 2) * 9 * 4 + (r & 3)) * 4 + s;
      acc = two ? seg_dot2<2, 9, 16>(W, hs + s * SEG, 4 * SEG) : float2(seg_dot<2, 9, 16>(W, hs + s * SEG), 0.0f);
    }
    float scl = ts >= 0 ? ds[size_t(ts) * H + r] : t3 >= 0 ? ds3[size_t(t3) * H + r] : t5 >= 0 ? ds5[size_t(t5) * H + r] : ds6[size_t(t6) * H + r];
    float a0 = acc.x, a1 = acc.y;
    a0 += simd_shuffle_xor(a0, 2);
    a0 += simd_shuffle_xor(a0, 1);
    a1 += simd_shuffle_xor(a1, 2);
    a1 += simd_shuffle_xor(a1, 1);
    if (s == 0) {
      y[p * H + r] = half(a0 * scl);
      if (two) y[uint(p1) * H + r] = half(a1 * scl);
    }
  }
// ===== kVExpAN
  // Merged decode / verify pass of R rows (R <= 4), routed experts gate/up + swiglu for the 8 R (row, expert) pairs
  // p = row * 8 + k: the threadgroups of the first row that picked an expert decode its weights once for every row
  // that picked it (seg_dotn; the later rows' pairs exit). Per row bit-identical with kExpA (trellis experts; other
  // experts give h = 0 as kExpA without HAS_Q8). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512;
  constexpr uint SEG = 65;
  const uint p = threadgroup_position_in_grid.y;
  const uint row = p / 8;
  const int e = idx[p];
  for (uint q = 0; q < row * 8; ++q) if (idx[q] == e) return;
  uint pm[4] = {p, 0, 0, 0};
  uint nm = 1;
  for (uint r2 = row + 1; r2 < uint(R); ++r2)
    for (uint k = 0; k < 8; ++k) if (idx[r2 * 8 + k] == e) pm[nm++] = r2 * 8 + k;
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + sg * RP;
  threadgroup half2 xs[4 * 16 * SEG];
  if (tr) {
    for (uint m = 0; m < nm; ++m) {
      const uint XO = (pm[m] / 8) * 2048;
      for (uint i = tid; i < 1024; i += 256) xs[m * 16 * SEG + (i / 64) * SEG + i % 64] = half2(xh[XO + 2 * i], xh[XO + 2 * i + 1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float4 vg = 0.0f, vu = 0.0f;
    if (tr) {
      uint s = lane % 16, which = lane / 16;
      uint row_w = which * I + rp;
      float4 acc;
      float scl;
      if (ts >= 0) {
        auto W = gv + size_t(ts) * 1024 * 17 * 16 + (size_t(row_w >> 2) * 17 * 4 + (row_w & 3)) * 16 + s;
        acc = seg_dotn<4, 17, 64>(W, xs + s * SEG, 16 * SEG, nm);
        scl = gs[size_t(ts) * 1024 + row_w];
      } else if (t3 >= 0) {
        auto W = gv3 + size_t(t3) * 1024 * 25 * 16 + (size_t(row_w >> 2) * 25 * 4 + (row_w & 3)) * 16 + s;
        acc = seg_dotn<6, 25, 64>(W, xs + s * SEG, 16 * SEG, nm);
        scl = gs3[size_t(t3) * 1024 + row_w];
      } else if (t5 >= 0) {
        auto W = gv5 + size_t(t5) * 1024 * 13 * 16 + (size_t(row_w >> 2) * 13 * 4 + (row_w & 3)) * 16 + s;
        acc = seg_dotn<3, 13, 64>(W, xs + s * SEG, 16 * SEG, nm);
        scl = gs5[size_t(t5) * 1024 + row_w];
      } else {
        auto W = gv6 + size_t(t6) * 1024 * 9 * 16 + (size_t(row_w >> 2) * 9 * 4 + (row_w & 3)) * 16 + s;
        acc = seg_dotn<2, 9, 64>(W, xs + s * SEG, 16 * SEG, nm);
        scl = gs6[size_t(t6) * 1024 + row_w];
      }
      float4 a = acc * scl;
      for (uint o = 8; o > 0; o >>= 1) a += simd_shuffle_xor(a, o);
      vg = simd_shuffle(a, 0);
      vu = simd_shuffle(a, 16);
    }
    if (lane == 0) {
      for (uint m = 0; m < nm; ++m) {
        half g = half(vg[m]), u = half(vu[m]);
        half sgm = half(1.0f / (1.0f + exp(-float(g))));
        half sl = half(float(g) * float(sgm));
        h[pm[m] * I + rp] = tr ? half(float(sl) * float(u)) : half(0.0h);
      }
    }
  }
// ===== kVExpBN
  // Merged decode / verify pass of R rows, routed experts down for the 8 R pairs, one weight decode per distinct expert
  // for every row that picked it (see kVExpAN). Per row bit-identical with kExpB (trellis experts; others give y = 0).
  // Grid ((2048 * 4 / (256 * RB)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512, H = 2048;
  constexpr uint SEG = 65;
  const uint p = threadgroup_position_in_grid.y;
  const uint row = p / 8;
  const int e = idx[p];
  for (uint q = 0; q < row * 8; ++q) if (idx[q] == e) return;
  uint pm[4] = {p, 0, 0, 0};
  uint nm = 1;
  for (uint r2 = row + 1; r2 < uint(R); ++r2)
    for (uint k = 0; k < 8; ++k) if (idx[r2 * 8 + k] == e) pm[nm++] = r2 * 8 + k;
  int ts = tslot[e], t3 = t3slot[e], t5 = t5slot[e], t6 = t6slot[e];
  bool tr = ts >= 0 || t3 >= 0 || t5 >= 0 || t6 >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      if (lane == 0) for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(0.0h);
    }
    return;
  }
  threadgroup float fv[I];
  threadgroup half2 hs[4 * 4 * SEG];
  for (uint m = 0; m < nm; ++m) {
    const uint pmm = pm[m];
    for (uint i = tid; i < I; i += 256) fv[i] = float(h[pmm * I + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < I; i += 256) fv[i] = float(half(fv[i] * float(sdn[i])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1; len < I; len <<= 1) {
      uint i = (tid / len) * (2 * len) + tid % len;
      float a = fv[i], b = fv[i + len];
      fv[i] = a + b; fv[i + len] = a - b;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < I / 2; i += 256) hs[m * 4 * SEG + (i / 64) * SEG + i % 64] = half2(half(fv[2 * i]), half(fv[2 * i + 1]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
    uint r = g / 4, s = g % 4;
    float4 acc;
    if (ts >= 0) {
      auto W = dv + size_t(ts) * H * 17 * 4 + (size_t(r >> 2) * 17 * 4 + (r & 3)) * 4 + s;
      acc = seg_dotn<4, 17, 16>(W, hs + s * SEG, 4 * SEG, nm);
    } else if (t3 >= 0) {
      auto W = dv3 + size_t(t3) * H * 25 * 4 + (size_t(r >> 2) * 25 * 4 + (r & 3)) * 4 + s;
      acc = seg_dotn<6, 25, 16>(W, hs + s * SEG, 4 * SEG, nm);
    } else if (t5 >= 0) {
      auto W = dv5 + size_t(t5) * H * 13 * 4 + (size_t(r >> 2) * 13 * 4 + (r & 3)) * 4 + s;
      acc = seg_dotn<3, 13, 16>(W, hs + s * SEG, 4 * SEG, nm);
    } else {
      auto W = dv6 + size_t(t6) * H * 9 * 4 + (size_t(r >> 2) * 9 * 4 + (r & 3)) * 4 + s;
      acc = seg_dotn<2, 9, 16>(W, hs + s * SEG, 4 * SEG, nm);
    }
    float scl = ts >= 0 ? ds[size_t(ts) * H + r] : t3 >= 0 ? ds3[size_t(t3) * H + r] : t5 >= 0 ? ds5[size_t(t5) * H + r] : ds6[size_t(t6) * H + r];
    float4 a = acc;
    a += simd_shuffle_xor(a, 2);
    a += simd_shuffle_xor(a, 1);
    if (s == 0) {
      for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(a[m] * scl);
    }
  }
// ===== kGroupedNax2

  constexpr uint S = C / 128, G = S / 4, NBLK = C / 64, NSUB = 64 / XK, NFS = XK / 16, NSTEP = NBLK * NSUB;
  static_assert(S % 4 == 0 && XK % 16 == 0 && 64 % XK == 0, "K block");
  constexpr uint NTH = 32 * NSW * NSTK, WR = BN / NSW, FW = WR / 16, TR = BM / NSTK, FT = TR / 16;
  static_assert(FW * 16 * NSW == BN && FT * 16 * NSTK == BM && FT % 2 == 0, "tile shape");
  constexpr uint LD = XK + 8, XPT = BM * XK / (4 * NTH), LDO = BN + 8;
  static_assert(XPT * 4 * NTH == BM * XK, "X tile");
  threadgroup half xs[BM * LDO > 2 * BM * LD ? BM * LDO : 2 * BM * LD];
  const uint tile = threadgroup_position_in_grid.y, n0 = threadgroup_position_in_grid.x * BN;
  const int slot = tiles[tile * 4], kb = tiles[tile * 4 + 1], row0 = tiles[tile * 4 + 2], nr = tiles[tile * 4 + 3];
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  const short2 cc = BaseNAXFrag::get_coord();          // lane: fragment row fm (and fm + 8), columns fn .. fn + 3
  const uint fn = cc.x, fm = cc.y;
  const uint sw = sg % NSW, stk = sg / NSW;
  const uint wrow0 = n0 + sw * WR, tb = stk * TR;      // this simdgroup: W rows wrow0 .. + WR, tokens tb .. + TR
  const int ntf = (nr - int(tb) + 15) / 16;            // token fragments in use
  const half2 ka = half2(as_type<half>(ushort(0x1EEE))), kc = half2(as_type<half>(ushort(0xC931)));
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
  // 4 consecutive states starting at bit sh of (hi:lo) -> mul1 (fp16, bit-exact with the encoder table)
  #define NAX2_QUAD(KB_, lo, hi, sh, o)                                                                   \
  {                                                                                                       \
    ulong win = (ulong(lo) | (ulong(hi) << 32)) >> (sh);                                                  \
    uint y4[4];                                                                                           \
    STEEL_PRAGMA_UNROLL                                                                                   \
    for (uint e = 0; e < 4; ++e) {                                                                        \
      uint xa = (uint(win >> (KB_ * e)) & 0xFFFFu) * 0x83DCD12Du;                                         \
      y4[e] = (((xa & 0x00FF00FFu) + ((xa >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;                     \
    }                                                                                                     \
    o = half4(fma(as_type<half2>(y4[0] | (y4[1] << 16) | 0x64006400u), ka, kc),                           \
              fma(as_type<half2>(y4[2] | (y4[3] << 16) | 0x64006400u), ka, kc));                          \
  }
  #define NAX2_KLOOP(KB_, VB)                                                                             \
  {                                                                                                       \
    constexpr uint NW = (127 * KB_ + 16 + 31) / 32;   /* words per segment: 17, 25, 13, 9 (k 4, 6, 3, 2) */ \
    constexpr uint NWB = KB_ * 12 / 32 + 2;           /* words per stream per block: 3, 4, 3, 2 */        \
    const device uint* V = VB + size_t(slot) * R * NW * S;                                                \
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
      /* the block's states start at bit 16 k (blk / G): at k = 3 mid-word for odd blk / G, shifted down */ \
      const bool odd = KB_ % 2 == 1 && (blk / G) % 2 == 1;                                                \
      STEEL_PRAGMA_UNROLL                                                                                 \
      for (uint fw = 0; fw < FW; ++fw)                                                                    \
        STEEL_PRAGMA_UNROLL                                                                               \
        for (uint i = 0; i < 2; ++i)                                                                      \
          STEEL_PRAGMA_UNROLL                                                                             \
          for (uint j = 0; j < NWB; ++j) {                                                                \
            wd[fw][i][j] = odd ? (wn[fw][i][j] >> 16) | (j + 1 < NWB ? wn[fw][i][j + 1] << 16 : 0u) : wn[fw][i][j]; \
            uint w = KB_ * 16 * nk / 32 + j;                                                              \
            wn[fw][i][j] = (nb < NBLK && w < NW) ? V[off[fw][i] + 4 * ng + w * 4 * S] : 0u;               \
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
              const uint bq = KB_ * 4 * F, wq = bq >> 5;                                                  \
              NAX2_QUAD(KB_, wd[fw][i][wq], wd[fw][i][wq + 1], bq & 31, o)                                \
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
  if (kb == 4) NAX2_KLOOP(4, v4) else if (kb == 6) NAX2_KLOOP(6, v6) else if (kb == 3) NAX2_KLOOP(3, v3) else NAX2_KLOOP(2, v2)
  // epilogue: C^T * row scale -> threadgroup [token][BN] (reusing the X buffers) -> 16-byte row chunks of Y
  const device float* SB = (kb == 4 ? s4 : kb == 6 ? s6 : kb == 3 ? s3 : s2) + size_t(slot) * R;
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
// ===== kRouterTopK

  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  constexpr uint NSG = E / 32;
  threadgroup float red[NSG];
  threadgroup float bcast;
  threadgroup int redi_[NSG];
  float l = float(logits[tid]);
  // max
  float m = simd_max(l);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float mm = red[0]; for (uint i = 1; i < NSG; ++i) mm = max(mm, red[i]); bcast = mm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p = exp(l - bcast);
  float s = simd_sum(p);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { float ss = 0.0f; for (uint i = 0; i < NSG; ++i) ss += red[i]; bcast = ss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  p = p / bcast;                                   // softmax probability (float32)
  // top-K (the K largest in order, ties to the lower index): for NSG K <= 64 candidates in two levels without
  // threadgroup barriers per round (each simdgroup's top K by shuffles, then simdgroup 0 picks the top K of the NSG K
  // candidates; the same entries in the same order as K rounds of a threadgroup argmax), else K threadgroup rounds
  constexpr bool FAST = NSG * K <= 64;
  constexpr uint NC = FAST ? NSG * K : 1;
  threadgroup float cv[NC];
  threadgroup int ci[NC];
  threadgroup float topv[K];
  threadgroup int topi[K];
  float cur = p;
  if (FAST) {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { cv[sg * K + k] = v; ci[sg * K + k] = i; }
      if (int(tid) == i) cur = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      constexpr uint CPL = (NC + 31) / 32;
      float cvl[CPL];
      int cil[CPL];
      for (uint c = 0; c < CPL; ++c) {
        uint j = c * 32 + lane;
        cvl[c] = j < NC ? cv[j] : -2.0f;
        cil[c] = j < NC ? ci[j] : 0x7fffffff;
      }
      for (uint k = 0; k < K; ++k) {
        float v = cvl[0]; int i = cil[0];
        for (uint c = 1; c < CPL; ++c) if (cvl[c] > v || (cvl[c] == v && cil[c] < i)) { v = cvl[c]; i = cil[c]; }
        for (uint o = 16; o > 0; o >>= 1) {
          float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
          if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        if (lane == 0) { topv[k] = v; topi[k] = i; }
        for (uint c = 0; c < CPL; ++c) if (cil[c] == i) cvl[c] = -1.0f;
      }
    }
  } else {
    for (uint k = 0; k < K; ++k) {
      float v = cur; int i = int(tid);
      for (uint o = 16; o > 0; o >>= 1) {
        float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(i, o);
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
      }
      if (lane == 0) { red[sg] = v; redi_[sg] = i; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float bv = red[0]; int bi = redi_[0];
        for (uint j = 1; j < NSG; ++j) if (red[j] > bv || (red[j] == bv && redi_[j] < bi)) { bv = red[j]; bi = redi_[j]; }
        topv[k] = bv; topi[k] = bi;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(tid) == topi[k]) cur = -1.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) sum += topv[k];
    for (uint k = 0; k < K; ++k) { idx[k] = topi[k]; w[k] = static_cast<OutT>(topv[k] / sum); }
  }
