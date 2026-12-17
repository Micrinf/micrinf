// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Trellis codec shared by the expert and dense kernels: the codec type and its decode helpers, the segment dots
// (decode and matrix-unit forms), the rotation helpers of the dense tensors. kHeader: the mul1 / trellis_state helpers
// (state to fp16 value).
//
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
// ===== kCodec

// A part codec (src/codec.rs) as compile-time constants: state t of a segment is the 16-bit window at bit
// trellis_off<C>(t) = floor((t + 1) NB / 128) - floor(NB / 128) of the segment's NW words, read cyclically
// (trellis_wrap); value = codebook CB (0: mul1, 1: 3INST with the store's constants MULT, ADD, MASK, XOR for the
// part's rate, compile-time like the layout: the decode's instruction sequence is the same for every constant set).
// Segment walk of seg_dot: groups of GB blocks of 8 values
// (WPG whole words, every window offset inside a group constant; at 1.25 bits (NB 160) the group is the whole segment,
// 5 words). Blocks of 16 states of kGroupedNax2: BB bits each, at
// most BSH bits into their first word, NWB words hold every window of a block.
template <uint NB_, uint NW_, uint CB_, uint MULT_, uint ADD_, uint MASK_, uint XOR_> struct TrellisCodec {
  enum : uint {
    NB = NB_,
    NW = NW_,
    INST3 = CB_,
    MULT = MULT_,
    ADD = ADD_,
    MASK = MASK_,
    XOR = XOR_,
    GB = NB_ % 512 == 0 ? 1 : NB_ % 256 == 0 ? 2 : NB_ % 128 == 0 ? 4 : NB_ % 64 == 0 ? 8 : 16,
    WPG = GB * NB_ / 512,
    BB = NB_ / 8,
    BSH = BB % 32 == 0 ? 0 : BB % 16 == 0 ? 16 : BB % 8 == 0 ? 24 : 28,
    NWB = (BSH + BB - NB_ / 128 + 16 + 31) / 32,
  };
};
// bit offset of state t in its segment's stream (relative to a group or a block start for t inside it)
template <typename C> constexpr uint trellis_off(uint t) { return (t + 1) * C::NB / 128 - C::NB / 128; }
// word index of stream word wi < 2 NW: the stream is cyclic (free-first-state codecs never reach NW)
template <typename C> constexpr uint trellis_wrap(uint wi) { return wi < C::NW ? wi : wi - C::NW; }

// byte sum of the mul1 product of state st (<= 1020): the two 16-bit lanes' byte-pair sums, added as 16-bit values
inline ushort mul1_bsum(uint st) {
  uint x = st * 0x83DCD12Du;
  ushort2 p = as_type<ushort2>((x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu));
  return p.x + p.y;
}
inline half2 mul1_pair(uint st0, uint st1) {
  half2 hv = as_type<half2>(ushort2(mul1_bsum(st0), mul1_bsum(st1)) | ushort2(0x6400));
  return fma(hv, half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}
// 3INST values of two states with the constants of codec C: m = ((s * MULT + ADD) & MASK) ^ XOR read as two fp16
// (lo, hi), value = lo + hi (one fp16 add)
template <typename C> inline half2 inst3_pair(uint st0, uint st1) {
  uint m0 = ((st0 * uint(C::MULT) + uint(C::ADD)) & uint(C::MASK)) ^ uint(C::XOR);
  uint m1 = ((st1 * uint(C::MULT) + uint(C::ADD)) & uint(C::MASK)) ^ uint(C::XOR);
  half2 h0 = as_type<half2>(m0), h1 = as_type<half2>(m1);
  return half2(h0.x + h0.y, h1.x + h1.y);
}
// codebook values of two states of codec C
template <typename C> inline half2 trellis_pair(uint st0, uint st1) {
  if (C::INST3) return inst3_pair<C>(st0, st1);
  return mul1_pair(st0, st1);
}
// codebook values of the 4 consecutive states t0 .. t0 + 3 of a block (t0 % 4 == 0, compile-time): the 64-bit word pair
// (hi:lo) shifted down by sh holds state t0 at bit 0
template <typename C> inline half4 trellis_quad(uint lo, uint hi, uint sh, uint t0) {
  ulong win = (ulong(lo) | (ulong(hi) << 32)) >> sh;
  uint s[4];
  _Pragma("clang loop unroll(full)")
  for (uint e = 0; e < 4; ++e) s[e] = uint(win >> (trellis_off<C>(t0 + e) - trellis_off<C>(t0))) & 0xFFFFu;
  if (C::INST3) return half4(inst3_pair<C>(s[0], s[1]), inst3_pair<C>(s[2], s[3]));
  return half4(mul1_pair(s[0], s[1]), mul1_pair(s[2], s[3]));
}
// trellis_quad for codecs whose 4 states do not fit one 64-bit word pair (7-bit steps): each state's window read on
// its own from the block's words wd (state t0 + e at bit trellis_off(t0 + e) - trellis_off(t0) + b0, b0 = the quad's
// offset)
template <typename C> inline half4 trellis_quad_w(const thread uint* wd, uint b0, uint t0) {
  uint s[4];
  _Pragma("clang loop unroll(full)")
  for (uint e = 0; e < 4; ++e) {
    uint b = b0 + trellis_off<C>(t0 + e) - trellis_off<C>(t0), w = b >> 5, sh = b & 31;
    uint v = wd[w] >> sh;
    if (sh > 16) v |= wd[w + 1] << (32 - sh);
    s[e] = v & 0xFFFFu;
  }
  if (C::INST3) return half4(inst3_pair<C>(s[0], s[1]), inst3_pair<C>(s[2], s[3]));
  return half4(mul1_pair(s[0], s[1]), mul1_pair(s[2], s[3]));
}
// ===== kLib
// 16-bit trellis state at bit `o` (compile-time constant after unrolling) of the word window wv[]
inline uint trellis_win(const thread uint* wv, uint o) {
  uint w = o >> 5, sh = o & 31;
  if (sh <= 16) return (wv[w] >> sh) & 0xFFFFu;
  // a window across words w / w + 1: from the 16-bit-aligned word (wv[w].hi, wv[w + 1].lo), one shift
  uint mid = as_type<uint>(ushort2(as_type<ushort2>(wv[w]).y, as_type<ushort2>(wv[w + 1]).x));
  return (mid >> (sh - 16)) & 0xFFFFu;
}
// The routed experts' down-projection input of one pair, by one simdgroup: v = H (sdn * h) over 512 values
// (unnormalized Hadamard with the butterflies in increasing span, every add / subtract as the threadgroup version did:
// bit-identical); lane l holds values 16 l .. 16 l + 15 (spans 1-8 in registers, 16-256 across lanes); written as fp16
// pairs to hs[(i / 64) * 65 + i % 64].
template <typename PH, typename PS> inline void had512_sg(PH h, PS sdn, threadgroup half2* hs, uint lane) {
  float v[16];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 16; ++j) v[j] = float(half(float(h[lane * 16 + j]) * float(sdn[lane * 16 + j])));
  _Pragma("clang loop unroll(full)")
  for (uint len = 1; len < 16; len <<= 1)
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < 16; ++j)
      if ((j & len) == 0) {
        float a = v[j], b = v[j + len];
        v[j] = a + b;
        v[j + len] = a - b;
      }
  _Pragma("clang loop unroll(full)")
  for (uint m = 1; m < 32; m <<= 1) {
    const bool up = (lane & m) != 0;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < 16; ++j) {
      float o = simd_shuffle_xor(v[j], ushort(m));
      v[j] = up ? o - v[j] : v[j] + o;
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint q = 0; q < 8; ++q) {
    uint i = lane * 8 + q;
    hs[(i / 64) * 65 + i % 64] = half2(half(v[2 * q]), half(v[2 * q + 1]));
  }
}
// A1 canonical order: the arithmetic of the M5 neural accelerators' matmul2d (fp16 operands, fp32 destination,
// 16x16x32) with a segment's 128 values in the quarter mapping, reproduced on the ALU bit for bit. Quarter q = values
// 32 q .. 32 q + 31; step t (0..3) takes values 8 t .. 8 t + 7 of every quarter. Its 8 groups, in order (h, jj, qq) with
// c = 2 h + qq: values (32 jj + 8 t + 2 c, + 1) and (32 (jj + 2) + 8 t + 2 c, + 1) times the input's same values;
// products exact in fp32, group = fl(fl(p0 + p1) + fl(p2 + p3)), groups added one by one to the accumulator (from 0),
// fp32 round-to-nearest-even at every add. A segment's sum therefore does not depend on how many rows share its
// decode, nor on whether the ALU or the matrix units form it.
// X: input accessor, blk(m, b) = block b (values 8 b .. 8 b + 7) of input vector m as 4 fp16 pairs.
// seg_words: the segment's NW words (word stride S) into wv[0 .. NW], wv[NW] = wv[0] (the cyclic stream's wrap);
// seg_canon_r: the canonical sums from those words.
template <typename C, uint S, typename P> inline void seg_words(P W, thread uint* wv) {
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < C::NW; ++i) wv[i] = W[i * S];
  wv[C::NW] = wv[0];
}
template <typename C, uint NM, typename X> inline void seg_canon_r(const thread uint* wv, X x, thread float* acc);
template <typename C, uint S, uint NM, typename P, typename X>
inline void seg_canon(P W, X x, thread float* acc) {
  uint wv[C::NW + 1];
  seg_words<C, S>(W, wv);
  seg_canon_r<C, NM>(wv, x, acc);
}
template <typename C, uint NM, typename X> inline void seg_canon_r(const thread uint* wv, X x, thread float* acc) {
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) acc[m] = 0.0f;
  if (NM > 2) {
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 4; ++t) {
      half2 v[4][4];
      _Pragma("clang loop unroll(full)")
      for (uint q = 0; q < 4; ++q)
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < 4; ++c) {
          const uint i = 32 * q + 8 * t + 2 * c;
          v[q][c] = trellis_pair<C>(trellis_win(wv, trellis_off<C>(i)), trellis_win(wv, trellis_off<C>(i + 1)));
        }
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) {
        uint4 xb[4];
        _Pragma("clang loop unroll(full)")
        for (uint q = 0; q < 4; ++q) xb[q] = x.blk(m, 4 * q + t);
        float a = acc[m];
        _Pragma("clang loop unroll(full)")
        for (uint h = 0; h < 2; ++h)
          _Pragma("clang loop unroll(full)")
          for (uint jj = 0; jj < 2; ++jj)
            _Pragma("clang loop unroll(full)")
            for (uint qq = 0; qq < 2; ++qq) {
              const uint c = 2 * h + qq;
              const half2 wa = v[jj][c], wb = v[jj + 2][c];
              const half2 xa = as_type<half2>(xb[jj][c]), xc = as_type<half2>(xb[jj + 2][c]);
              const float pa = fma(float(wa.y), float(xa.y), float(wa.x) * float(xa.x));
              const float pb = fma(float(wb.y), float(xc.y), float(wb.x) * float(xc.x));
              a = a + (pa + pb);
            }
        acc[m] = a;
      }
    }
    return;
  }
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < 4; ++t) {
    uint4 xb[NM][4];
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < NM; ++m)
      _Pragma("clang loop unroll(full)")
      for (uint q = 0; q < 4; ++q) xb[m][q] = x.blk(m, 4 * q + t);
    _Pragma("clang loop unroll(full)")
    for (uint h = 0; h < 2; ++h)
      _Pragma("clang loop unroll(full)")
      for (uint jj = 0; jj < 2; ++jj)
        _Pragma("clang loop unroll(full)")
        for (uint qq = 0; qq < 2; ++qq) {
          const uint c = 2 * h + qq;
          const uint ia = 32 * jj + 8 * t + 2 * c, ib = ia + 64;
          const half2 wa = trellis_pair<C>(trellis_win(wv, trellis_off<C>(ia)), trellis_win(wv, trellis_off<C>(ia + 1)));
          const half2 wb = trellis_pair<C>(trellis_win(wv, trellis_off<C>(ib)), trellis_win(wv, trellis_off<C>(ib + 1)));
          _Pragma("clang loop unroll(full)")
          for (uint m = 0; m < NM; ++m) {
            const half2 xa = as_type<half2>(xb[m][jj][c]), xc = as_type<half2>(xb[m][jj + 2][c]);
            const float pa = fma(float(wa.y), float(xa.y), float(wa.x) * float(xa.x));
            const float pb = fma(float(wb.y), float(xc.y), float(wb.x) * float(xc.x));
            acc[m] = acc[m] + (pa + pb);
          }
        }
  }
}
// input accessors of seg_canon: NM vectors in threadgroup memory (vector m at xs + m XST, 64 half2 each); in device
// memory as 16-byte blocks (vector m at xs + off[m]); two device vectors
struct XinTg {
  const threadgroup half2* xs;
  uint xst;
  uint4 blk(uint m, uint b) const {
    const threadgroup half2* p = xs + m * xst + 4 * b;
    return uint4(as_type<uint>(p[0]), as_type<uint>(p[1]), as_type<uint>(p[2]), as_type<uint>(p[3]));
  }
};
struct XinOff {
  const device uint4* xs;
  const thread uint* off;
  uint4 blk(uint m, uint b) const { return xs[off[m] + b]; }
};
struct XinDev2 {
  const device uint4* x0;
  const device uint4* x1;
  uint4 blk(uint m, uint b) const { return m == 0 ? x0[b] : x1[b]; }
};
// The routed experts' segment dot of NM input vectors (accessor x): the half2 order of the pre-A1 engine (seg_half):
// per block of 8 values an fp16 fma chain from 0 per vector, then added into f32 in block order. One decode for all
// vectors, and every expert kernel takes the same order at every row count. The trellis dense tensors (c8_segn) take
// seg_canon.
template <typename C, uint S, uint NM, typename P, typename X>
inline void seg_half(P W, X x, thread float* acc) {
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) acc[m] = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) wv[q] = W[trellis_wrap<C>(g * WPG + q) * S];
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      uint4 xv[NM];
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) xv[m] = x.blk(m, g * GB + bb);
      half2 a[NM];
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) a[m] = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        const uint t = bb * 8 + 2 * j;
        const half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < NM; ++m) a[m] = fma(v, as_type<half2>(xv[m][j]), a[m]);
      }
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) acc[m] += float(a[m].x) + float(a[m].y);
    }
    wv[0] = wv[WPG];
  }
}
template <typename C, uint S, uint NM, typename P, typename X>
inline void seg_exp(P W, X x, thread float* acc) {
  seg_half<C, S, NM>(W, x, acc);
}
// dot of one 128-value segment of codec C (word stride S) with xs (64 half2), in the routed experts' order (seg_exp)
template <typename C, uint S, typename P>   // P: device or constant pointer (MLX puts tiny inputs in constant)
inline float seg_dot(P W, const threadgroup half2* xs) {
  float acc[1];
  seg_exp<C, S, 1>(W, XinTg{xs, 0}, acc);
  return acc[0];
}
// seg_dot with the input read from device memory (block b of 8 values = xv[b], one 16-byte load): same arithmetic
template <typename C, uint S, typename P>
inline float seg_dot_d(P W, const device uint4* xv) {
  float acc[1];
  seg_exp<C, S, 1>(W, XinDev2{xv, xv}, acc);
  return acc[0];
}
// seg_dot for exactly two input vectors (x0 at xs, x1 at xs + XST) sharing one decode; both always computed (no
// predicates: the caller ignores an absent row). Each vector's arithmetic is exactly seg_dot's.
template <typename C, uint S, typename P>
inline float2 seg_dot2(P W, const threadgroup half2* xs, uint XST) {
  float acc[2];
  seg_exp<C, S, 2>(W, XinTg{xs, XST}, acc);
  return float2(acc[0], acc[1]);
}
// seg_dot2 with the inputs read from device memory (block b of 8 values of vector m = xm[b]): same arithmetic
template <typename C, uint S, typename P>
inline float2 seg_dot2_d(P W, const device uint4* x0, const device uint4* x1) {
  float acc[2];
  seg_exp<C, S, 2>(W, XinDev2{x0, x1}, acc);
  return float2(acc[0], acc[1]);
}
// seg_dot for NM input vectors (vector m at xs + m XST) sharing one decode; each vector's arithmetic is exactly
// seg_dot's (merged decode passes: one decode per distinct expert for the rows that picked it).
template <typename C, uint S, uint NM, typename P>
inline float4 seg_dotm(P W, const threadgroup half2* xs, uint XST) {
  float acc[NM];
  seg_exp<C, S, NM>(W, XinTg{xs, XST}, acc);
  float4 r = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) r[m] = acc[m];
  return r;
}
// seg_dot for NM input vectors sharing one decode, read from device memory: block b (8 values) of vector m at
// xs[off[m] + b] (one 16-byte load per block and vector); each vector's arithmetic is exactly seg_dot's. Absent vectors
// repeat a present offset (computed, ignored by the caller).
template <typename C, uint S, uint NM, typename P>
inline void seg_dotg(P W, const device uint4* xs, const thread uint* off, thread float* acc) {
  seg_exp<C, S, NM>(W, XinOff{xs, off}, acc);
}
// seg_dotg for a runtime count nm (1..8): the smallest of 1 / 2 / 4 / 8 vectors that holds nm; acc and off hold 8
template <typename C, uint S, typename P>
inline void seg_dotgn(P W, const device uint4* xs, const thread uint* off, thread float* acc, uint nm) {
  if (nm <= 1) seg_dotg<C, S, 1>(W, xs, off, acc);
  else if (nm <= 2) seg_dotg<C, S, 2>(W, xs, off, acc);
  else if (nm <= 4) seg_dotg<C, S, 4>(W, xs, off, acc);
  else seg_dotg<C, S, 8>(W, xs, off, acc);
}
// The chunk of verify pair p (of np pairs; idx: expert per pair): the pairs that picked p's expert, in pair order, are
// taken 8 at a time; returns 0 unless p leads a chunk, else the chunk's size, its pairs in pm (pm[0] = p). Every lane
// of the simdgroup gets the same answer (lanes scan 32 pairs at a time).
template <typename P> inline uint vexp_chunk(P idx, uint np, uint p, uint lane, thread uint* pm) {
  const int e = idx[p];
  uint rank = 0, nm = 1;
  for (uint q0 = 0; q0 < np; q0 += 32) {
    const uint q = q0 + lane;
    const bool hit = q < np && idx[q] == e;
    const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    if (q0 < p) rank += popcount(p - q0 >= 32 ? bits : bits & ((1u << (p - q0)) - 1u));
    uint after = p + 1 <= q0 ? bits : p + 1 - q0 >= 32 ? 0u : bits & ~((1u << (p + 1 - q0)) - 1u);
    while (after != 0 && nm < 8) {
      pm[nm++] = q0 + ctz(after);
      after &= after - 1;
    }
  }
  return rank % 8 == 0 ? nm : 0;
}
// The gate/up + swiglu of the rows pm[0 .. nm) (pairs p = row * 8 + k; nm <= 8) that picked expert te, the output rows
// rp0 .. rp0 + RP - 1 of a simdgroup (kExpA's lanes: 16 segments of the gate row, 16 of the up row): one decode for
// all of them (seg_dotg), per row bit-identical with kExpA. Input row r = xh[r * 2048 ...] (pair p: row p / 8).
template <uint RP, typename PX, typename PV, typename PS>
inline void vexp_a_rows(const thread uint* pm, uint nm, TrellisExpert te, PX xh, PV gv, PS gs, device half* h,
                        uint rp0, uint lane) {
  constexpr uint I = 512;
  const bool tr = te.f >= 0;
  const uint s = lane % 16, which = lane / 16;
  const device uint4* xd = (const device uint4*)xh;
  uint off[8];
  for (uint m = 0; m < 8; ++m) off[m] = (pm[m] / 8) * 256 + s * 16;
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float vg[8], vu[8];
    if (tr) {
      uint row_w = which * I + rp;
      float acc[8];
      TRELLIS_SWITCH(te.f, seg_dotgn<TC, 64>(trellis_row<NW, 16>(gv, te, 1024, row_w) + s, xd, off, acc, nm);)
      float scl = gs[size_t(te.slot) * 1024 + row_w];
      for (uint m = 0; m < nm; ++m) {
        float a = acc[m] * scl;
        for (uint o = 8; o > 0; o >>= 1) a += simd_shuffle_xor(a, o);
        vg[m] = simd_shuffle(a, 0);
        vu[m] = simd_shuffle(a, 16);
      }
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
}
// The down projection of the rows pm[0 .. nm) (nm <= 8) that picked expert te, from kVHad's inputs hs (pair p at
// hs[p * 512 ...]): output rows (g0 + pass * 256 + thread) / 4 of RB passes of a threadgroup (kExpB's 4 segments per
// row), one decode for all rows, per row bit-identical with kExpB.
template <uint RB, typename PX, typename PV, typename PS>
inline void vexp_b_rows(const thread uint* pm, uint nm, TrellisExpert te, PX hs, PV dv, PS ds, device half* y,
                        uint g0, uint tid, uint lane, uint sg) {
  constexpr uint H = 2048;
  if (te.f < 0) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (g0 / 256 * 8 + pass) * 8 + sg;
      if (lane == 0) for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(0.0h);
    }
    return;
  }
  const device uint4* xd = (const device uint4*)hs;
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = g0 + pass * 256 + tid;
    uint r = g / 4, s = g % 4;
    uint off[8];
    for (uint m = 0; m < 8; ++m) off[m] = pm[m] * 64 + s * 16;
    float acc[8];
    TRELLIS_SWITCH(te.f, seg_dotgn<TC, 16>(trellis_row<NW, 4>(dv, te, H, r) + s, xd, off, acc, nm);)
    float scl = ds[size_t(te.slot) * H + r];
    for (uint m = 0; m < nm; ++m) {
      float a = acc[m];
      a += simd_shuffle_xor(a, 2);
      a += simd_shuffle_xor(a, 1);
      acc[m] = a;
    }
    if (s == 0) {
      for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(acc[m] * scl);
    }
  }
}
// seg_dotm for a runtime count nm (1..4)
template <typename C, uint S, typename P>
inline float4 seg_dotn(P W, const threadgroup half2* xs, uint XST, uint nm) {
  switch (nm) {
    case 1: return float4(seg_dot<C, S>(W, xs), 0.0f, 0.0f, 0.0f);
    case 2: return seg_dotm<C, S, 2>(W, xs, XST);
    case 3: return seg_dotm<C, S, 3>(W, xs, XST);
    default: return seg_dotm<C, S, 4>(W, xs, XST);
  }
}
// Prefill column tiles (not part of the A1 order: prefill rows need not match decode bits): a segment's dot with NM
// input vectors (block b of vector m at xs[off[m] + b]) in natural order, fp16 pair products accumulated per 8 values
// (half2 fma), the block sums added in fp32 (the pre-A1 seg_dot arithmetic).
template <typename C, uint S, uint NM, typename P>
inline void seg_fastg(P W, const device uint4* xs, const thread uint* off, thread float* acc) {
  uint wv[C::NW + 1];
  seg_words<C, S>(W, wv);
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) acc[m] = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint b = 0; b < 16; ++b) {
    half2 v[4];
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < 4; ++j) {
      const uint t = 8 * b + 2 * j;
      v[j] = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
    }
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < NM; ++m) {
      const uint4 x4 = xs[off[m] + b];
      half2 a2 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) a2 = fma(v[j], as_type<half2>(x4[j]), a2);
      acc[m] += float(a2.x) + float(a2.y);
    }
  }
}
template <typename C, uint S, typename P>
inline void seg_fastgn(P W, const device uint4* xs, const thread uint* off, thread float* acc, uint nm) {
  if (nm <= 1) seg_fastg<C, S, 1>(W, xs, off, acc);
  else if (nm <= 2) seg_fastg<C, S, 2>(W, xs, off, acc);
  else if (nm <= 4) seg_fastg<C, S, 4>(W, xs, off, acc);
  else seg_fastg<C, S, 8>(W, xs, off, acc);
}
// ===== kCanLib
// A1 canonical order on the neural accelerators (kXCanA / kXCanB; needs the MPP header): the twin of seg_canon.
// The words of quarter j (values 32 j .. 32 j + 31) of a segment (word stride S), shifted so that the state of value
// 32 j + u is the window at bit trellis_off<C>(u): the quarter starts at bit j NB / 4 (a multiple of 16).
template <typename C> struct CanQ {
  enum : uint { NQ = (C::NB / 4 - C::NB / 128 + 16 + 31) / 32 };
};
template <typename C, uint S, typename P> inline void can_qload(P W, uint j, thread uint* wq) {
  constexpr uint NQ = CanQ<C>::NQ;
  const uint b0 = j * (C::NB / 4), w0 = b0 >> 5, sh = b0 & 31;
  uint raw[NQ + 1];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i <= NQ; ++i) raw[i] = W[trellis_wrap<C>(w0 + i) * S];
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < NQ; ++i) wq[i] = sh ? (raw[i] >> sh) | (raw[i + 1] << (32 - sh)) : raw[i];
}
// One segment of a 16-row block x 16 tokens: 4 matmul2d 16x16x32 (fp16 operands, fp32 destination from 0) in the
// quarter mapping: lane (fm, j) supplies quarter j of weight rows wa (fragment row fm) and wb (fm + 8) and of the input
// rows xr0 (token fm) and xr1 (token fm + 8), values 8 t .. 8 t + 7 of the quarter at step t. The destination (rows
// fm, fm + 8 x tokens fn .. fn + 3) goes to part[row * 16 + token]. Its sums are seg_canon's, bit for bit.
// xcan_segr: the same, the destination elements into d[8] (rows fm, fm + 8 x tokens fn .. fn + 3: d[i * 4 + q]).
template <typename C, uint S, typename P>
inline void xcan_segr(P wa, P wb, uint j, const device half* xr0, const device half* xr1, thread float* d) {

  constexpr uint NQ = CanQ<C>::NQ;
  uint qa[NQ], qb[NQ];
  can_qload<C, S>(wa, j, qa);
  can_qload<C, S>(wb, j, qb);
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto cc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(op.template get_left_input_cooperative_tensor<half, half, float>())>,
      metal::remove_addrspace_t<decltype(op.template get_right_input_cooperative_tensor<half, half, float>())>, float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; ++i) cc[i] = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < 4; ++t) {
    half2 va[4], vb[4];
    _Pragma("clang loop unroll(full)")
    for (uint c = 0; c < 4; ++c) {
      const uint u = 8 * t + 2 * c;
      va[c] = trellis_pair<C>(trellis_win(qa, trellis_off<C>(u)), trellis_win(qa, trellis_off<C>(u + 1)));
      vb[c] = trellis_pair<C>(trellis_win(qb, trellis_off<C>(u)), trellis_win(qb, trellis_off<C>(u + 1)));
    }
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    const half4 x00 = *(const device half4*)(xr0 + 8 * t), x01 = *(const device half4*)(xr0 + 8 * t + 4);
    const half4 x10 = *(const device half4*)(xr1 + 8 * t), x11 = *(const device half4*)(xr1 + 8 * t + 4);
    ca[0] = va[0].x; ca[1] = va[0].y; ca[2] = va[1].x; ca[3] = va[1].y;
    ca[4] = vb[0].x; ca[5] = vb[0].y; ca[6] = vb[1].x; ca[7] = vb[1].y;
    ca[8] = va[2].x; ca[9] = va[2].y; ca[10] = va[3].x; ca[11] = va[3].y;
    ca[12] = vb[2].x; ca[13] = vb[2].y; ca[14] = vb[3].x; ca[15] = vb[3].y;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < 4; ++q) {
      cb[q] = x00[q];
      cb[4 + q] = x10[q];
      cb[8 + q] = x01[q];
      cb[12 + q] = x11[q];
    }
    op.run(ca, cb, cc);
  }
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 8; ++i) d[i] = cc[i];
}
template <typename C, uint S, typename P>
inline void xcan_seg(P wa, P wb, uint j, const device half* xr0, const device half* xr1, threadgroup float* part,
                     uint fm, uint fn) {
  float d[8];
  xcan_segr<C, S>(wa, wb, j, xr0, xr1, d);
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 2; ++i)
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < 4; ++q) part[(fm + 8 * i) * 16 + fn + q] = d[i * 4 + q];
}
// The segments' partials v[0 .. S) combined as the decode kernels' simd_shuffle_xor butterfly (d = S / 2 .. 1:
// v_s = v_s + v_(s ^ d)); the result is v[0]
template <uint S> inline void xcan_butterfly(thread float* v) {
  _Pragma("clang loop unroll(full)")
  for (uint d = S / 2; d > 0; d >>= 1) {
    float nv[S];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < S; ++q) nv[q] = v[q] + v[q ^ d];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < S; ++q) v[q] = nv[q];
  }
}
// kC8Can's segment sums of one 16-row tile of a tensor of codec C (S segments per row, L lane groups, KPS = L / NSG groups
// per simdgroup `sg`): v[k * 8 + i] = the segments gl + q L (gl = sg + k NSG) added in q order from 0, rows wa / wb the
// words of the tile's rows fm and fm + 8, x0 / x1 their input rows (as xcan_segr).
template <typename C, uint S, uint L, uint NSG, uint KPS, typename P>
inline void xcan_row_sums(P wa, P wb, uint j, uint sg, const device half* x0, const device half* x1, thread float* v) {
  constexpr uint SPL = S / L;
  _Pragma("clang loop unroll(full)")
  for (uint k = 0; k < KPS; ++k) {
    const uint gl = sg + k * NSG;
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) v[k * 8 + i] = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < SPL; ++q) {
      const uint g = gl + q * L;
      float d[8];
      xcan_segr<C, 4 * S>(wa + g, wb + g, j, x0 + 128 * g, x1 + 128 * g, d);
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) v[k * 8 + i] += d[i];
    }
  }
}
// ===== kC8Header

// FWHT of K values spread over NT threads (thread t holds elements t V .. t V + V - 1 in v[], V = K / NT; NT a
// multiple of 32, 32 V <= K): spans < V in registers, V .. 16 V across the lanes, 32 V .. K / 2 across the
// simdgroups through `tmp` (min(K, 2048) floats; every thread computes the NT / 32-point transform of its columns, the
// same butterflies in the same order). Every thread of the threadgroup must call it.
template <uint K, uint NT>
inline void c8_fwht(thread float* v, threadgroup float* tmp, uint tid) {
  constexpr uint V = K / NT, NSG = NT / 32;
  static_assert(V * NT == K && NSG * 32 == NT && V >= 1, "FWHT shape");
  const uint lane = tid % 32, sg = tid / 32;
  _Pragma("clang loop unroll(full)")
  for (uint len = 1; len < V; len <<= 1)
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < V; ++j)
      if ((j & len) == 0) {
        float a = v[j], b = v[j + len];
        v[j] = a + b;
        v[j + len] = a - b;
      }
  _Pragma("clang loop unroll(full)")
  for (uint m = 1; m < 32; m <<= 1) {
    const bool up = (lane & m) != 0;
    _Pragma("clang loop unroll(full)")
    for (uint j = 0; j < V; ++j) {
      float o = simd_shuffle_xor(v[j], ushort(m));
      v[j] = up ? o - v[j] : v[j] + o;
    }
  }
  if (NSG > 1) {
    constexpr uint CH = K < 2048 ? K : 2048, ROUNDS = K / CH, VR = V / ROUNDS;
    static_assert(VR * ROUNDS == V, "FWHT rounds");
    for (uint r = 0; r < ROUNDS; ++r) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)")
      for (uint jj = 0; jj < VR; ++jj) tmp[(sg * 32 + lane) * VR + jj] = v[r * VR + jj];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)")
      for (uint jj = 0; jj < VR; ++jj) {
        float a[NSG];
        _Pragma("clang loop unroll(full)")
        for (uint s = 0; s < NSG; ++s) a[s] = tmp[(s * 32 + lane) * VR + jj];
        _Pragma("clang loop unroll(full)")
        for (uint len = 1; len < NSG; len <<= 1)
          _Pragma("clang loop unroll(full)")
          for (uint s = 0; s < NSG; ++s)
            if ((s & len) == 0) {
              float x = a[s], y = a[s + len];
              a[s] = x + y;
              a[s + len] = x - y;
            }
        v[r * VR + jj] = a[sg];
      }
    }
  }
}

// x' = H (signs * x) of K inputs xf(i) (fp16) into xs as fp16 pairs at [(p / 64) * 65 + p % 64] (seg_dot's segment
// layout, 65 half2 per segment); a threadgroup of NT threads; ends with a barrier.
template <uint K, uint NT, typename XF>
inline void c8_rotate(XF xf, const device char* sgn, threadgroup half2* xs, threadgroup float* tmp, uint tid) {
  constexpr uint V = K / NT;
  float v[V];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < V; ++j) {
    uint i = tid * V + j;
    v[j] = float(half(xf(i))) * float(sgn[i]);
  }
  c8_fwht<K, NT>(v, tmp, tid);
  threadgroup half* xh = (threadgroup half*)xs;
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < V; ++j) {
    uint i = tid * V + j, p = i / 2;
    xh[2 * ((p / 64) * 65 + p % 64) + (i & 1)] = half(v[j]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// input functors (fp16 values, as the INT8 kernels' inputs)
struct c8_x_plain {
  const device half* x;
  half operator()(uint i) const { return x[i]; }
};
template <uint K> struct c8_x_swiglu {
  const device half* gu;
  half operator()(uint i) const { return q4_silu(gu[i]) * gu[K + i]; }
};
template <uint NS> struct c8_x_hyper_act {
  const device half* dn;
  half operator()(uint i) const {
    half t = dn[i] / half(NS);
    return t * q4_sigmoid(t);
  }
};
// word 0 of segment 0 of row `row` of a rows4 tensor (NW words per segment, S segments per row)
template <uint NW, uint S> inline const device uint* c8_row4(const device uint* W, uint row) {
  return W + (size_t(row >> 2) * NW * 4 + (row & 3)) * S;
}

// kC8Deq's values of one row (word 0 of segment 0 at R, S segments of the row, V values per thread): state of value i of
// the thread's run -> codebook value * scale.
template <typename C, uint S, uint V>
inline void c8_deq_vals(const device uint* R, float scl, uint tid, thread float* v) {
  constexpr uint NW = C::NW;
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < V; ++j) {
    const uint i = tid * V + j, g = i / 128, p = trellis_off<C>(i % 128), wi = p >> 5;
    const uint w0 = R[g + (wi % NW) * 4 * S], w1 = R[g + ((wi + 1) % NW) * 4 * S];
    const uint st = uint(((ulong(w1) << 32) | ulong(w0)) >> (p & 31)) & 0xFFFFu;
    v[j] = float(trellis_pair<C>(st, st).x) * scl;
  }
}
// ===== kC8Dot
// One 128-value segment of codec C (word stride WS) against NR input vectors x' (fp16), walked as seg_dot (groups of
// whole words, compile-time window offsets) with one decode for all vectors. FA 0: per block of 8 values an fp16 fma
// chain from 0, then added into f32 (seg_dot's arithmetic, as the routed experts); FA 1: every product added into f32
// by fma in value order; FA 2: the A1 canonical order (seg_canon of kLib: the arithmetic of the neural accelerators'
// matmul2d in the quarter mapping, so kC8Can forms the same sums); FA 3: f32 in two chains (even / odd values); FA 4:
// f32 per block of 8 values, then added into f32 (3 and 4: accumulation experiments). x' of vector m: pair p (values
// 2 p, 2 p + 1) at X::pair(m, p). c8_segn: any NR, the segment dots into r[NR]; c8_seg: NR <= 4 as a float4 (the
// same arithmetic per vector whatever NR is).
// seg_canon's input blocks (values 8 b .. 8 b + 7 of vector m) from a pair accessor
template <typename X> struct c8_blk {
  X x;
  uint4 blk(uint m, uint b) const {
    return uint4(as_type<uint>(x.pair(m, 4 * b)), as_type<uint>(x.pair(m, 4 * b + 1)),
                 as_type<uint>(x.pair(m, 4 * b + 2)), as_type<uint>(x.pair(m, 4 * b + 3)));
  }
};
template <typename C, uint WS, uint NR, uint FA, typename X, typename P>
inline void c8_segn(P W, X x, thread float* r) {
  if (FA == 2) {
    seg_canon<C, WS, NR>(W, c8_blk<X>{x}, r);
    return;
  }
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc[NR], acc2[NR];
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NR; ++m) acc[m] = acc2[m] = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) wv[q] = W[trellis_wrap<C>(g * WPG + q) * WS];
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a[NR];
      float b[NR];
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NR; ++m) {
        a[m] = half2(0.0h);
        b[m] = 0.0f;
      }
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j, p = (g * GB + bb) * 4 + j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < NR; ++m) {
          half2 xp = x.pair(m, p);
          if (FA == 1) {
            acc[m] = fma(float(v.x), float(xp.x), acc[m]);
            acc[m] = fma(float(v.y), float(xp.y), acc[m]);
          } else if (FA == 3) {
            acc[m] = fma(float(v.x), float(xp.x), acc[m]);
            acc2[m] = fma(float(v.y), float(xp.y), acc2[m]);
          } else if (FA == 4) {
            b[m] = fma(float(v.x), float(xp.x), b[m]);
            b[m] = fma(float(v.y), float(xp.y), b[m]);
          } else {
            a[m] = fma(v, xp, a[m]);
          }
        }
      }
      if (FA == 0) {
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < NR; ++m) acc[m] += float(a[m].x) + float(a[m].y);
      } else if (FA == 4) {
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < NR; ++m) acc[m] += b[m];
      }
    }
    wv[0] = wv[WPG];
  }
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NR; ++m) r[m] = FA == 3 ? acc[m] + acc2[m] : acc[m];
}
template <typename C, uint WS, uint NR, uint FA, typename X, typename P>
inline float4 c8_seg(P W, X x) {
  static_assert(NR <= 4, "c8_seg: at most 4 vectors (c8_segn for more)");
  float a[NR];
  c8_segn<C, WS, NR, FA>(W, x, a);
  float4 r = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NR; ++m) r[m] = a[m];
  return r;
}
// x' accessors: one segment in threadgroup memory (64 half2), or NR vectors' segments in device memory (vector m at
// x + m XST half2)
struct c8_xs_tg {
  const threadgroup half2* xs;
  half2 pair(uint, uint p) const { return xs[p]; }
};
struct c8_xs_dev {
  const device half2* x;
  uint xst;
  half2 pair(uint m, uint p) const { return x[m * xst + p]; }
};

// The dot of row `row` (a rows4 tensor of codec C, S = K / 128 segments) with x' in xs, reduced over the row's L lanes
// (lane % L = segment group): every lane of the row returns the sum. Segments g = lane % L + q L (q < S / L) are
// added in q order, then the lanes by xor shuffles L / 2 .. 1. Call with every lane of the simdgroup.
template <typename C, uint K, uint FA>
inline float c8_row_dot(const device uint* W, uint row, bool live, const threadgroup half2* xs, uint lane) {
  constexpr uint S = K / 128, L = S < 32 ? S : 32, SPL = S / L;
  const uint gl = lane % L;
  float acc = 0.0f;
  if (live) {
    const device uint* R = c8_row4<C::NW, S>(W, row);
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < SPL; ++q) acc += c8_seg<C, 4 * S, 1, FA>(R + gl + q * L, c8_xs_tg{xs + (gl + q * L) * 65})[0];
  }
  _Pragma("clang loop unroll(full)")
  for (uint o = L / 2; o > 0; o >>= 1) acc += simd_shuffle_xor(acc, ushort(o));
  return acc;
}
// A fused pair (rows N0 .. a second tensor placed right after the first, rows4: its words start N0 S NW words on) whose
// tensors may have different rates: CK = the first tensor's bits per weight, the second's shifted left by 4 (0: the
// same rate). The rows of a threadgroup (simdgroup, 16-row tile) lie in one tensor (N0 is a multiple of its row
// count), so every lane of a simdgroup takes the same branch; one rate is the code of a single tensor (CK < 16).
// c8_pair_row_dot: c8_row_dot of row `row` of the pair.
template <uint CK, uint N0, uint K, uint FA>
inline float c8_pair_row_dot(const device uint* W, uint row, bool live, const threadgroup half2* xs, uint lane) {
  constexpr uint B1 = CK & 15u, B2 = CK >> 4, S = K / 128;
  if (B2 == 0 || row < N0) return c8_row_dot<DenseCodec<B1>, K, FA>(W, row, live, xs, lane);
  return c8_row_dot<DenseCodec<B2>, K, FA>(W + size_t(N0) * S * DenseCodec<B1>::NW, row - N0, live, xs, lane);
}
// The row sums of kC8MvN of one row (word 0 of its segment 0 at W, S segments, lane group gl of L; xr = the row's
// tensor's x' rows, vector m NT K halves further on): the segments gl + q L added in q order into acc[R].
template <typename C, uint S, uint L, uint R, uint FA, uint NT, uint K>
inline void c8_mvn_row(const device uint* W, uint gl, const device half* xr, thread float* acc) {
  constexpr uint SPL = S / L;
  _Pragma("clang loop unroll(full)")
  for (uint q = 0; q < SPL; ++q) {
    const uint g = gl + q * L;
    const device half2* x0 = (const device half2*)xr + g * 64;
    float a[R];
    c8_segn<C, 4 * S, R, FA>(W + g, c8_xs_dev{x0, NT * K / 2}, a);
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) acc[m] += a[m];
  }
}
