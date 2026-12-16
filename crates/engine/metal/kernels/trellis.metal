// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Trellis expert kernels. Expert weights are stored as bitshift-trellis codes decoded on the fly. How a part (gate_up or
// down) of a record is coded - its codec: stream bits per segment, words per segment, codebook - comes from the format
// table in src/store.rs (codecs: src/codec.rs), whose generated header (store::metal_header: TRELLIS_SWITCH, the
// per-expert map entry TrellisExpert, the bank addressing, then kCodec below) precedes these kernels.
// Each kernel locates an expert through the per-expert map `emap` of its projection's bank (gate_up: gv, gs; down: dv,
// ds; shared by all formats) and runs its decode for the expert's part codec through TRELLIS_SWITCH. kGroupedNax2
// multiplies with the MLX NAX tiles of nax.metal (MIT, Apple).
//
//   kHeader       mul1 / trellis_state helpers (state -> fp16 value)
//   kCodec        the codec type and its decode helpers (part of store::metal_header)
//   kLib          trellis_win, seg_dot: decode + dot product of one 128-value segment
//   kExpA, kExpB  fused routed experts of one decode token (gate/up + swiglu, then down)
//   kVExpA, kVExpB  the same for a 2-row verify pass, one weight decode per distinct expert
//   kVExpAN, kVExpBN  merged passes of up to 4 rows, one weight decode per distinct expert
//   kVExpAG, kVHad, kVExpBG  verify passes of up to 16 rows grouped by expert (one decode per chunk of rows)
//   kXGroup, kXGather, kXColA / B  grouped verify passes: picks grouped into expert tiles, column tiles
//                 (few rows: kVExpAG's decode); experts of more rows on kXCanA / B
//   kGroupedNax2  prefill: grouped trellis GEMM on the neural accelerators (Y^T = W X^T per expert tile)
//   kPfColA / B   prefill: the experts with few rows of a chunk as column tiles (one decode per 8 rows, ALU)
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
// seg_canon for MW weight rows (W[r]: row r's segment, word stride S) and ONE input vector (accessor x, vector 0):
// the input's values converted to fp32 once per step for all rows; each row's arithmetic is seg_canon's (bit for bit)
template <typename C, uint S, uint MW, typename P, typename X>
inline void seg_canon_w(const thread P* W, X x, thread float* acc) {
  constexpr uint NW = C::NW;
  uint wv[MW][NW + 1];
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < MW; ++r) {
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < NW; ++i) wv[r][i] = W[r][i * S];
    wv[r][NW] = wv[r][0];
    acc[r] = 0.0f;
  }
  _Pragma("clang loop unroll(full)")
  for (uint t = 0; t < 4; ++t) {
    float2 xf[4][4];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < 4; ++q) {
      const uint4 b = x.blk(0, 4 * q + t);
      xf[q][0] = float2(as_type<half2>(b.x));
      xf[q][1] = float2(as_type<half2>(b.y));
      xf[q][2] = float2(as_type<half2>(b.z));
      xf[q][3] = float2(as_type<half2>(b.w));
    }
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < MW; ++r) {
      half2 v[4][4];
      _Pragma("clang loop unroll(full)")
      for (uint q = 0; q < 4; ++q)
        _Pragma("clang loop unroll(full)")
        for (uint c = 0; c < 4; ++c) {
          const uint i = 32 * q + 8 * t + 2 * c;
          v[q][c] = trellis_pair<C>(trellis_win(wv[r], trellis_off<C>(i)), trellis_win(wv[r], trellis_off<C>(i + 1)));
        }
      float a = acc[r];
      _Pragma("clang loop unroll(full)")
      for (uint h = 0; h < 2; ++h)
        _Pragma("clang loop unroll(full)")
        for (uint jj = 0; jj < 2; ++jj)
          _Pragma("clang loop unroll(full)")
          for (uint qq = 0; qq < 2; ++qq) {
            const uint c = 2 * h + qq;
            const half2 wa = v[jj][c], wb = v[jj + 2][c];
            const float2 xa = xf[jj][c], xc = xf[jj + 2][c];
            const float pa = fma(float(wa.y), xa.y, float(wa.x) * xa.x);
            const float pb = fma(float(wb.y), xc.y, float(wb.x) * xc.x);
            a = a + (pa + pb);
          }
      acc[r] = a;
    }
  }
}
// The routed experts' segment dot of NM input vectors (accessor x): with A1_EXPERTS 1 (store::a1_experts,
// MICRINF_A1_EXPERTS=1) the A1 canonical order (seg_canon, twin of kXCanA / kXCanB), else the half2 order of the pre-A1
// engine (seg_half, the default): per block of 8 values an fp16 fma chain from 0 per vector, then added into f32 in block
// order. One decode for all vectors either way, and every expert kernel takes the same order at every row count. The
// trellis dense tensors (c8_segn) always take seg_canon.
#ifndef A1_EXPERTS
#define A1_EXPERTS 1
#endif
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
  if (A1_EXPERTS) seg_canon<C, S, NM>(W, x, acc);
  else seg_half<C, S, NM>(W, x, acc);
}
// seg_canon_w (MW rows, one input vector: kExpAW / kExpBW) in the routed experts' order
template <typename C, uint S, uint MW, typename P, typename X>
inline void seg_exp_w(const thread P* W, X x, thread float* acc) {
  if (A1_EXPERTS) {
    seg_canon_w<C, S, MW>(W, x, acc);
    return;
  }
  _Pragma("clang loop unroll(full)")
  for (uint r = 0; r < MW; ++r) seg_half<C, S, 1>(W[r], x, acc + r);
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
// ===== kExpA

  constexpr uint I = 512;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const uint XO = (k / XDIV) * 2048;   // input row of this pair (decode: XDIV = K -> row 0)
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + sg * RP;
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float vg = 0.0f, vu = 0.0f;
    if (tr) {
      uint s = lane % 16, which = lane / 16;
      uint row = which * I + rp;
      float acc;
      TRELLIS_SWITCH(te.f, acc = seg_dot_d<TC, 64>(trellis_row<NW, 16>(gv, te, 1024, row) + s, (const device uint4*)(xh + XO) + s * 16) * gs[size_t(te.slot) * 1024 + row];)
      for (uint o = 8; o > 0; o >>= 1) acc += simd_shuffle_xor(acc, o);
      vg = simd_shuffle(acc, 0);
      vu = simd_shuffle(acc, 16);
    }
    if (lane == 0) {
      half g = half(vg), u = half(vu);
      half sgm = half(1.0f / (1.0f + exp(-float(g))));
      half sl = half(float(g) * float(sgm));
      h[k * I + rp] = tr ? half(float(sl) * float(u)) : half(0.0h);
    }
  }
// ===== kExpAW
  // kExpA with MW gate/up rows per lane at once (lane = segment of MW consecutive rows): the input segment's values
  // converted once per step for all MW rows (seg_canon_w; each row's sum is seg_canon's, bit for bit). Grid
  // ((512 / (8 MW)) * 256, K, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const uint XO = (k / XDIV) * 2048;
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint rp0 = threadgroup_position_in_grid.x * (8 * MW) + sg * MW;
  float vg[MW], vu[MW];
  for (uint q = 0; q < MW; ++q) vg[q] = vu[q] = 0.0f;
  if (tr) {
    uint s = lane % 16, which = lane / 16;
    float acc[MW];
    TRELLIS_SWITCH(te.f, {
      const device uint* wr[MW];
      for (uint q = 0; q < MW; ++q) wr[q] = trellis_row<NW, 16>(gv, te, 1024, which * I + rp0 + q) + s;
      const device uint4* xv = (const device uint4*)(xh + XO) + s * 16;
      seg_exp_w<TC, 64, MW>(wr, XinDev2{xv, xv}, acc);
      for (uint q = 0; q < MW; ++q) acc[q] *= gs[size_t(te.slot) * 1024 + which * I + rp0 + q];
    })
    for (uint q = 0; q < MW; ++q) {
      float a = acc[q];
      for (uint o = 8; o > 0; o >>= 1) a += simd_shuffle_xor(a, o);
      vg[q] = simd_shuffle(a, 0);
      vu[q] = simd_shuffle(a, 16);
    }
  }
  if (lane == 0) {
    for (uint q = 0; q < MW; ++q) {
      half g = half(vg[q]), u = half(vu[q]);
      half sgm = half(1.0f / (1.0f + exp(-float(g))));
      half sl = half(float(g) * float(sgm));
      h[k * I + rp0 + q] = tr ? half(float(sl) * float(u)) : half(0.0h);
    }
  }
// ===== kExpB

  constexpr uint I = 512, H = 2048;
  constexpr uint SEG = 65;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      if (lane == 0) y[k * H + r] = half(0.0h);
    }
    return;
  }
  threadgroup half2 hs[4 * SEG];
  if (sg == 0) had512_sg(h + k * I, sdn, hs, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
    uint r = g / 4, s = g % 4;
    float acc;
    TRELLIS_SWITCH(te.f, acc = seg_dot<TC, 16>(trellis_row<NW, 4>(dv, te, H, r) + s, hs + s * SEG);)
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    float scl = ds[size_t(te.slot) * H + r];
    if (s == 0) y[k * H + r] = half(acc * scl);
  }
// ===== kExpBW
  // kExpB with MW down rows per thread (thread = segment s of rows MW (g / 4) .. + MW - 1): the input segment's values
  // converted once per step for all MW rows (seg_canon_w; each row's sum is seg_canon's, bit for bit). Grid
  // ((2048 * 4 / (256 MW)) * 256, K, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512, H = 2048;
  constexpr uint SEG = 65;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint j = tid; j < 64 * MW; j += 256) y[k * H + threadgroup_position_in_grid.x * 64 * MW + j] = half(0.0h);
    return;
  }
  threadgroup half2 hs[4 * SEG];
  if (sg == 0) had512_sg(h + k * I, sdn, hs, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint g = threadgroup_position_in_grid.x * 256 + tid;
  const uint r0 = (g / 4) * MW, s = g % 4;
  float acc[MW];
  TRELLIS_SWITCH(te.f, {
    const device uint* wr[MW];
    for (uint q = 0; q < MW; ++q) wr[q] = trellis_row<NW, 4>(dv, te, H, r0 + q) + s;
    seg_exp_w<TC, 16, MW>(wr, XinTg{hs + s * SEG, 0}, acc);
  })
  for (uint q = 0; q < MW; ++q) {
    float a = acc[q];
    a += simd_shuffle_xor(a, 2);
    a += simd_shuffle_xor(a, 1);
    float scl = ds[size_t(te.slot) * H + r0 + q];
    if (s == 0) y[k * H + r0 + q] = half(a * scl);
  }
// ===== kVExpA
  // Verify pass of 2 rows, routed experts gate/up + swiglu for the 16 (row, expert) pairs p = row * 8 + k: the
  // threadgroups of the first pair of each distinct expert decode its weights once for both rows when both rows picked
  // it (seg_dot2; the other row's pair threadgroups exit), else for the one row. Per row bit-identical with kExpA
  // (trellis experts; other experts give h = 0 as in kExpA). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 16, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512;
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
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + sg * RP;
  const device uint4* xv0 = (const device uint4*)(xh + (p / 8) * 2048);
  const device uint4* xv1 = (const device uint4*)(xh + 2048);
  for (uint q = 0; q < RP; ++q) {
    uint rp = rp0 + q;
    float2 vg = 0.0f, vu = 0.0f;
    if (tr) {
      uint s = lane % 16, which = lane / 16;
      uint row = which * I + rp;
      float2 acc;
      float scl;
      TRELLIS_SWITCH(te.f,
        auto W = trellis_row<NW, 16>(gv, te, 1024, row) + s;
        if (two) acc = seg_dot2_d<TC, 64>(W, xv0 + s * 16, xv1 + s * 16);
        else acc = float2(seg_dot_d<TC, 64>(W, xv0 + s * 16), 0.0f);
      )
      scl = gs[size_t(te.slot) * 1024 + row];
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
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      if (lane == 0) for (uint m = 0; m < nm; ++m) y[(m == 0 ? p : uint(p1)) * H + r] = half(0.0h);
    }
    return;
  }
  threadgroup half2 hs[2 * 4 * SEG];
  if (sg < nm) had512_sg(h + (sg == 0 ? p : uint(p1)) * I, sdn, hs + sg * 4 * SEG, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
    uint r = g / 4, s = g % 4;
    float2 acc;
    TRELLIS_SWITCH(te.f,
      auto W = trellis_row<NW, 4>(dv, te, H, r) + s;
      acc = two ? seg_dot2<TC, 16>(W, hs + s * SEG, 4 * SEG) : float2(seg_dot<TC, 16>(W, hs + s * SEG), 0.0f);
    )
    float scl = ds[size_t(te.slot) * H + r];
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
  // experts give h = 0 as in kExpA). Input row r = xh[r * 2048 ...].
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
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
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
      TRELLIS_SWITCH(te.f, acc = seg_dotn<TC, 64>(trellis_row<NW, 16>(gv, te, 1024, row_w) + s, xs + s * SEG, 16 * SEG, nm);)
      scl = gs[size_t(te.slot) * 1024 + row_w];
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
  const TrellisExpert te = trellis_expert(emap, e);
  const bool tr = te.f >= 0;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_position_in_threadgroup.x;
  if (!tr) {
    for (uint pass = 0; pass < RB * 8; ++pass) {
      uint r = (threadgroup_position_in_grid.x * RB * 8 + pass) * 8 + sg;
      if (lane == 0) for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(0.0h);
    }
    return;
  }
  threadgroup half2 hs[4 * 4 * SEG];
  if (sg < nm) had512_sg(h + pm[sg] * I, sdn, hs + sg * 4 * SEG, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pass = 0; pass < RB; ++pass) {
    uint g = (threadgroup_position_in_grid.x * RB + pass) * 256 + tid;
    uint r = g / 4, s = g % 4;
    float4 acc;
    TRELLIS_SWITCH(te.f, acc = seg_dotn<TC, 16>(trellis_row<NW, 4>(dv, te, H, r) + s, hs + s * SEG, 4 * SEG, nm);)
    float scl = ds[size_t(te.slot) * H + r];
    float4 a = acc;
    a += simd_shuffle_xor(a, 2);
    a += simd_shuffle_xor(a, 1);
    if (s == 0) {
      for (uint m = 0; m < nm; ++m) y[pm[m] * H + r] = half(a[m] * scl);
    }
  }
// ===== kVExpAG
  // Verify pass of R rows (R <= 16), routed experts gate/up + swiglu for the 8 R (row, expert) pairs p = row * 8 + k,
  // grouped by expert: the pairs that picked an expert (in pair order) are taken 8 at a time by the threadgroups of
  // each chunk's first pair, which decode the weights once for the chunk's rows (vexp_a_rows, rows read from device
  // memory; the other pairs' threadgroups exit). Per row bit-identical with kExpA (trellis experts; other experts give
  // h = 0 as in kExpA). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  const uint p = threadgroup_position_in_grid.y;
  uint pm[8] = {p, p, p, p, p, p, p, p};
  const uint nm = vexp_chunk(idx, 8 * uint(R), p, thread_index_in_simdgroup, pm);
  if (nm == 0) return;
  const uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + simdgroup_index_in_threadgroup * RP;
  vexp_a_rows<RP>(pm, nm, trellis_expert(emap, idx[p]), xh, gv, gs, h, rp0, thread_index_in_simdgroup);
// ===== kVHad
  // Verify pass: the routed experts' down-projection input of pair p = 8 y + simdgroup (signs + Hadamard by had512_sg,
  // exactly kExpB's staging) as fp16 to device memory, hs[p * 512 ...]. Grid (256, pairs / 8, 1), threadgroup
  // (256, 1, 1).
  constexpr uint I = 512, SEG = 65;
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const uint p = threadgroup_position_in_grid.y * 8 + sg;
  threadgroup half2 hv[8][4 * SEG];
  had512_sg(h + p * I, sdn, hv[sg], lane);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device half2* o = (device half2*)(hs + p * I);
  for (uint i = lane; i < I / 2; i += 32) o[i] = hv[sg][(i / 64) * SEG + i % 64];
// ===== kVExpBG
  // Verify pass of R rows (R <= 16), routed experts down for the 8 R pairs from kVHad's inputs hs, grouped by expert
  // as kVExpAG (one decode per chunk of at most 8 rows that picked the expert, rows read from device memory).
  // Per row bit-identical with kExpB (trellis experts; others give y = 0).
  // Grid ((2048 * 4 / (256 * RB)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  const uint p = threadgroup_position_in_grid.y;
  uint pm[8] = {p, p, p, p, p, p, p, p};
  const uint nm = vexp_chunk(idx, 8 * uint(R), p, thread_index_in_simdgroup, pm);
  if (nm == 0) return;
  vexp_b_rows<RB>(pm, nm, trellis_expert(emap, idx[p]), hs, dv, ds, y, threadgroup_position_in_grid.x * RB * 256,
                  thread_position_in_threadgroup.x, thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
// ===== kXGroup
  // Expert tiles of a grouped verify pass of R rows (one threadgroup; thread e = expert e): the 8 R (row, expert)
  // picks p = row * 8 + k grouped by expert into gp (expert by expert, each expert's picks in pair order); an expert
  // with n >= SMIN picks gets staged tiles st[i] = (expert, rows, first pick, 0) of at most CAP rows (kXCanA /
  // kXCanB: one decode of the expert per tile), one with 1 <= n < SMIN column tiles ct[i] of at most 8 rows
  // (kXColA / kXColB: per row bit-identical with kExpA / kExpB; SMIN past R: an exact pass);
  // cnt = (staged tiles, column tiles). Grid (256, 1, 1), threadgroup (256, 1, 1).
  const uint e = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  constexpr uint NP = 8 * uint(R);
  threadgroup uint4 tot[8];
  uint n = 0;
  for (uint q = 0; q < NP; ++q) n += uint(idx[q] == int(e));
  const bool st = n >= uint(SMIN);
  const uint nst = st ? (n + uint(CAP) - 1) / uint(CAP) : 0u;   // staged tiles of at most CAP rows
  const uint nct = st ? 0u : (n + 7) / 8;                       // column tiles of at most 8 rows
  const uint4 own = uint4(n, nst, nct, 0u);
  uint4 pre = simd_prefix_exclusive_sum(own);
  if (lane == 31) tot[sg] = pre + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 all = 0;
  for (uint g = 0; g < 8; ++g) {
    if (g < sg) pre += tot[g];
    all += tot[g];
  }
  for (uint i = 0; i < nst; ++i)
    ((device uint4*)stiles)[pre.y + i] = uint4(e, min(uint(CAP), n - uint(CAP) * i), pre.x + uint(CAP) * i, 0);
  for (uint i = 0; i < nct; ++i) ((device uint4*)ctiles)[pre.z + i] = uint4(e, min(8u, n - 8 * i), pre.x + 8 * i, 0);
  if (e == 0) {
    cnt[0] = all.y;
    cnt[1] = all.z;
  }
  uint k = pre.x;
  for (uint q = 0; q < NP && k < pre.x + n; ++q)
    if (idx[q] == int(e)) gp[k++] = q;
// ===== kXGather
  // Rows of the grouped picks gp as a dense matrix: out[g * W ...] = x[(gp[g] / DIV) * W ...] (W fp16 values a row;
  // gate/up: the input rows, DIV 8; down: kVHad's rows, DIV 1). Grid (W / 8, 8 R, 1), threadgroup (W / 8, 1, 1).
  const uint g = threadgroup_position_in_grid.y, i = thread_position_in_threadgroup.x;
  ((device uint4*)(out + size_t(g) * W))[i] = ((const device uint4*)(x + size_t(gp[g] / DIV) * W))[i];
// ===== kXColA
  // Column tiles of a grouped verify pass (kXGroup: experts with fewer than SMIN rows): gate/up + swiglu of tile
  // t = threadgroup y as kVExpAG (vexp_a_rows: per row bit-identical with kExpA). Grid ((512 / (8 RP)) * 256, 8 R, 1),
  // threadgroup (256, 1, 1); tiles past cnt[1] exit.
  const uint t = threadgroup_position_in_grid.y;
  if (t >= cnt[1]) return;
  const uint4 tile = ((const device uint4*)ctiles)[t];
  uint pm[8];
  for (uint m = 0; m < 8; ++m) pm[m] = gp[tile.z + min(m, tile.y - 1)];
  const uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + simdgroup_index_in_threadgroup * RP;
  vexp_a_rows<RP>(pm, tile.y, trellis_expert(emap, int(tile.x)), xh, gv, gs, h, rp0, thread_index_in_simdgroup);
// ===== kXColB
  // Column tiles of a grouped verify pass: the down projection of tile t = threadgroup y as kVExpBG (vexp_b_rows).
  // Grid ((2048 * 4 / (256 * RB)) * 256, 8 R, 1), threadgroup (256, 1, 1); tiles past cnt[1] exit.
  const uint t = threadgroup_position_in_grid.y;
  if (t >= cnt[1]) return;
  const uint4 tile = ((const device uint4*)ctiles)[t];
  uint pm[8];
  for (uint m = 0; m < 8; ++m) pm[m] = gp[tile.z + min(m, tile.y - 1)];
  vexp_b_rows<RB>(pm, tile.y, trellis_expert(emap, int(tile.x)), hs, dv, ds, y, threadgroup_position_in_grid.x * RB * 256,
                  thread_position_in_threadgroup.x, thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
// ===== kPfColA
  // Column tiles of a prefill chunk: the kPfMoeTiles tiles of the experts with fewer than MINR rows in the chunk (one tile
  // each; kGroupedNax2 skips them; a row's sum does not depend on its position in the tile), gate_up
  // of tile t = threadgroup y, one weight decode per 8 rows (seg_dotgn; FAST: seg_fastgn), lanes as kExpA (16 segments of the gate row,
  // 16 of the up row), y[row 2I + n] = fp16(sum * scale) as kGroupedNax2 writes it; input row of tile row r = xi[r].
  // Grid ((512 / 8) * 256, NT, 1), threadgroup (256, 1, 1).
  constexpr uint I = 512;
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
// ===== kPfColB
  // Column tiles of a prefill chunk (see kPfColA): the down projection of tile t, thread = segment of an output row
  // (kExpB's 4 segments a row), input row r of the tile = x[r] (kPfMoeAct's rows), y[row H + n] = fp16(sum * scale).
  // Grid ((2048 * 4 / 256) * 256, NT, 1), threadgroup (256, 1, 1).
  constexpr uint H = 2048;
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
// ===== kGroupedNax2

  constexpr uint S = C / 128, G = S / 4, NBLK = C / 64, NSUB = 64 / XK, NFS = XK / 16, NSTEP = NBLK * NSUB;
  static_assert(S % 4 == 0 && XK % 16 == 0 && 64 % XK == 0, "K block");
  constexpr uint NTH = 32 * NSW * NSTK, WR = BN / NSW, FW = WR / 16, TR = BM / NSTK, FT = TR / 16;
  static_assert(FW * 16 * NSW == BN && FT * 16 * NSTK == BM && FT % 2 == 0, "tile shape");
  constexpr uint LD = XK + 8, XPT = BM * XK / (4 * NTH), LDO = BN + 8;
  static_assert(XPT * 4 * NTH == BM * XK, "X tile");
  threadgroup half xs[BM * LDO > 2 * BM * LD ? BM * LDO : 2 * BM * LD];
  const uint tile = threadgroup_position_in_grid.y, n0 = threadgroup_position_in_grid.x * BN;
  const TrellisExpert te = trellis_expert(emap, tiles[tile * 4]);   // tile: expert, first row, rows (kPfMoeTiles)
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
// ===== kXCanA
  // A1 expert tiles on the neural accelerators (exact): gate/up + swiglu of kXGroup's staged tiles (expert, rows
  // n <= 16, first grouped row), per row bit-identical with kExpA: every segment's sum in the A1 canonical order
  // (xcan_seg = seg_canon on the matrix units), times the row scale, the butterfly over the 16 segments, kExpA's swiglu.
  // Threadgroup = 16 simdgroups (simdgroup s = segment s) x 8 output columns c0 ..: fragment rows fm = gate rows
  // c0 + fm, fragment rows fm + 8 = up rows I + c0 + fm. Grid ((I / 8) * 512, tiles, 1), threadgroup (512, 1, 1).
  constexpr uint C = 2048, R = 1024, I = 512, S = C / 128;
  const uint tile = threadgroup_position_in_grid.y;
  if (tile >= cnt[0]) return;
  const uint4 st4 = ((const device uint4*)stiles)[tile];
  const TrellisExpert te = trellis_expert(emap, int(st4.x));
  const uint row0 = st4.z, nr = st4.y;
  const uint c0 = threadgroup_position_in_grid.x * 8, tid = thread_position_in_threadgroup.x;
  if (te.f < 0) {
    for (uint e = tid; e < nr * 8; e += 512) h[size_t(gp[row0 + e / 8]) * I + c0 + e % 8] = half(0.0h);
    return;
  }
  const uint lane = thread_index_in_simdgroup, s = simdgroup_index_in_threadgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  threadgroup float part[S * 16 * 16];
  const device half* xr0 = gx + size_t(row0 + min(fm, nr - 1)) * C + s * 128 + 32 * j;
  const device half* xr1 = gx + size_t(row0 + min(fm + 8, nr - 1)) * C + s * 128 + 32 * j;
  TRELLIS_SWITCH(te.f, xcan_seg<TC, 64>(trellis_row<NW, 16>(gv, te, R, c0 + fm) + s,
                                         trellis_row<NW, 16>(gv, te, R, I + c0 + fm) + s, j, xr0, xr1,
                                         part + s * 256, fm, 4 * j);)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 8 * nr) {
    const uint c = tid % 8, t = tid / 8;
    const float sg = gs[size_t(te.slot) * R + c0 + c], su = gs[size_t(te.slot) * R + I + c0 + c];
    float vg[S], vu[S];
    for (uint q = 0; q < S; ++q) {
      vg[q] = part[(q * 16 + c) * 16 + t] * sg;
      vu[q] = part[(q * 16 + c + 8) * 16 + t] * su;
    }
    xcan_butterfly<S>(vg);
    xcan_butterfly<S>(vu);
    const half g = half(vg[0]), u = half(vu[0]);
    const half sgm = half(1.0f / (1.0f + exp(-float(g))));
    const half sl = half(float(g) * float(sgm));
    h[size_t(gp[row0 + t]) * I + c0 + c] = half(float(sl) * float(u));
  }
// ===== kXCanB
  // A1 expert tiles on the neural accelerators (exact): the down projection of kXGroup's staged tiles from the grouped
  // kVHad rows ghs, per row bit-identical with kExpB (segments in the A1 canonical order, butterfly over the 4
  // segments, row scale). Threadgroup = 16 simdgroups: 4 blocks of 16 output rows x 4 segments (simdgroup = block 4 +
  // segment); 64 output rows c0 .. per threadgroup. Grid ((H / 64) * 512, tiles, 1), threadgroup (512, 1, 1).
  constexpr uint C = 512, H = 2048, S = C / 128;
  const uint tile = threadgroup_position_in_grid.y;
  if (tile >= cnt[0]) return;
  const uint4 st4 = ((const device uint4*)stiles)[tile];
  const TrellisExpert te = trellis_expert(emap, int(st4.x));
  const uint row0 = st4.z, nr = st4.y;
  const uint c0 = threadgroup_position_in_grid.x * 64, tid = thread_position_in_threadgroup.x;
  if (te.f < 0) {
    for (uint e = tid; e < nr * 64; e += 512) y[size_t(gp[row0 + e / 64]) * H + c0 + e % 64] = half(0.0h);
    return;
  }
  const uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, s = sgi % S, blk = sgi / S;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  threadgroup float part[16 * 16 * 16];
  const device half* xr0 = ghs + size_t(row0 + min(fm, nr - 1)) * C + s * 128 + 32 * j;
  const device half* xr1 = ghs + size_t(row0 + min(fm + 8, nr - 1)) * C + s * 128 + 32 * j;
  const uint r0 = c0 + 16 * blk;
  TRELLIS_SWITCH(te.f, xcan_seg<TC, 16>(trellis_row<NW, 4>(dv, te, H, r0 + fm) + s,
                                         trellis_row<NW, 4>(dv, te, H, r0 + fm + 8) + s, j, xr0, xr1,
                                         part + sgi * 256, fm, 4 * j);)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < 64 * nr; e += 512) {
    const uint rr = e % 64, t = e / 64, b = rr / 16, fr = rr % 16;
    float v[S];
    for (uint q = 0; q < S; ++q) v[q] = part[((b * S + q) * 16 + fr) * 16 + t];
    xcan_butterfly<S>(v);
    y[size_t(gp[row0 + t]) * H + c0 + rr] = half(v[0] * ds[size_t(te.slot) * H + c0 + rr]);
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
