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
// ===== kCodec

// A part codec (src/codec.rs) as compile-time constants: state t of a segment is the 16-bit window at bit
// trellis_off<C>(t) = floor((t + 1) NB / 128) - floor(NB / 128) of the segment's NW words, read cyclically
// (trellis_wrap); value = codebook CB (0: mul1, 1: 3INST). Segment walk of seg_dot: groups of GB blocks of 8 values
// (WPG whole words, every window offset inside a group constant). Blocks of 16 states of kGroupedNax2: BB bits each, at
// most BSH bits into their first word, NWB words hold every window of a block.
template <uint NB_, uint NW_, uint CB_> struct TrellisCodec {
  enum : uint {
    NB = NB_,
    NW = NW_,
    INST3 = CB_,
    GB = NB_ % 512 == 0 ? 1 : NB_ % 256 == 0 ? 2 : NB_ % 128 == 0 ? 4 : 8,
    WPG = GB * NB_ / 512,
    BB = NB_ / 8,
    BSH = BB % 32 == 0 ? 0 : BB % 16 == 0 ? 16 : 24,
    NWB = (BSH + BB - NB_ / 128 + 16 + 31) / 32,
  };
};
// bit offset of state t in its segment's stream (relative to a group or a block start for t inside it)
template <typename C> constexpr uint trellis_off(uint t) { return (t + 1) * C::NB / 128 - C::NB / 128; }
// word index of stream word wi < 2 NW: the stream is cyclic (free-first-state codecs never reach NW)
template <typename C> constexpr uint trellis_wrap(uint wi) { return wi < C::NW ? wi : wi - C::NW; }

inline half2 mul1_pair(uint st0, uint st1) {
  uint x0 = st0 * 0x83DCD12Du, x1 = st1 * 0x83DCD12Du;
  uint b0 = (((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;
  uint b1 = (((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;
  half2 hv = half2(as_type<half>(ushort(b0 | 0x6400u)), as_type<half>(ushort(b1 | 0x6400u)));
  return fma(hv, half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}
// 3INST values of two states: m = ((s * 89226354 + 64248484) & 0x8FFF8FFF) ^ 0x3B603B60 read as two fp16 (lo, hi),
// value = lo + hi (one fp16 add)
inline half2 inst3_pair(uint st0, uint st1) {
  uint m0 = ((st0 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  uint m1 = ((st1 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  half2 h0 = as_type<half2>(m0), h1 = as_type<half2>(m1);
  return half2(h0.x + h0.y, h1.x + h1.y);
}
// codebook values of two states of codec C
template <typename C> inline half2 trellis_pair(uint st0, uint st1) {
  if (C::INST3) return inst3_pair(st0, st1);
  return mul1_pair(st0, st1);
}
// codebook values of the 4 consecutive states t0 .. t0 + 3 of a block (t0 % 4 == 0, compile-time): the 64-bit word pair
// (hi:lo) shifted down by sh holds state t0 at bit 0
template <typename C> inline half4 trellis_quad(uint lo, uint hi, uint sh, uint t0) {
  ulong win = (ulong(lo) | (ulong(hi) << 32)) >> sh;
  uint s[4];
  _Pragma("clang loop unroll(full)")
  for (uint e = 0; e < 4; ++e) s[e] = uint(win >> (trellis_off<C>(t0 + e) - trellis_off<C>(t0))) & 0xFFFFu;
  if (C::INST3) return half4(inst3_pair(s[0], s[1]), inst3_pair(s[2], s[3]));
  uint y4[4];
  _Pragma("clang loop unroll(full)")
  for (uint e = 0; e < 4; ++e) {
    uint xa = s[e] * 0x83DCD12Du;
    y4[e] = (((xa & 0x00FF00FFu) + ((xa >> 8) & 0x00FF00FFu)) * 0x00010001u) >> 16;
  }
  const half2 ka = half2(as_type<half>(ushort(0x1EEE))), kc = half2(as_type<half>(ushort(0xC931)));
  return half4(fma(as_type<half2>(y4[0] | (y4[1] << 16) | 0x64006400u), ka, kc),
               fma(as_type<half2>(y4[2] | (y4[3] << 16) | 0x64006400u), ka, kc));
}
// ===== kLib
// 16-bit trellis state at bit `o` (compile-time constant after unrolling) of the word window wv[]
inline uint trellis_win(const thread uint* wv, uint o) {
  uint w = o >> 5, sh = o & 31;
  uint v = wv[w] >> sh;
  if (sh > 16) v |= wv[w + 1] << (32 - sh);
  return v & 0xFFFFu;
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
// dot of one 128-value segment of codec C (word stride S) with xs (64 half2), MLX-free trellis arithmetic: per block of
// 8 values an fp16 accumulator, then summed into float in block order. The stream is walked in groups of whole words
// (C::GB blocks in C::WPG words, e.g. 4 bits: 1 word = 1 block; 6: 3 words = 2 blocks; 3: 3 words = 4 blocks; 2: 1
// word = 2 blocks; 1.5: 6 words = 8 blocks) so every window offset inside a group is constant.
template <typename C, uint S, typename P>   // P: device or constant pointer (MLX puts tiny inputs in constant)
inline float seg_dot(P W, const threadgroup half2* xs) {
  constexpr uint GB = C::GB;     // blocks per group
  constexpr uint WPG = C::WPG;   // words per group
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = W[trellis_wrap<C>(wi) * S];
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a2 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
        a2 = fma(v, xs[(g * GB + bb) * 4 + j], a2);
      }
      acc += float(a2.x) + float(a2.y);
    }
    wv[0] = wv[WPG];
  }
  return acc;
}

// seg_dot with the input read from device memory (block b of 8 values = xv[b], one 16-byte load): same arithmetic
template <typename C, uint S, typename P>
inline float seg_dot_d(P W, const device uint4* xv) {
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = W[trellis_wrap<C>(wi) * S];
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      const uint4 x4 = xv[g * GB + bb];
      half2 a2 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
        a2 = fma(v, as_type<half2>(x4[j]), a2);
      }
      acc += float(a2.x) + float(a2.y);
    }
    wv[0] = wv[WPG];
  }
  return acc;
}
// seg_dot for exactly two input vectors (x0 at xs, x1 at xs + XST) sharing one decode; both always computed (no
// predicates: the caller ignores an absent row). Each vector's arithmetic is exactly seg_dot's.
template <typename C, uint S, typename P>
inline float2 seg_dot2(P W, const threadgroup half2* xs, uint XST) {
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc0 = 0.0f, acc1 = 0.0f;
  const threadgroup half2* xs1 = xs + XST;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = W[trellis_wrap<C>(wi) * S];
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a0 = half2(0.0h), a1 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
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

// seg_dot2 with the inputs read from device memory (block b of 8 values of vector m = xm[b]): same arithmetic
template <typename C, uint S, typename P>
inline float2 seg_dot2_d(P W, const device uint4* x0, const device uint4* x1) {
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = W[trellis_wrap<C>(wi) * S];
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      const uint4 y0 = x0[g * GB + bb], y1 = x1[g * GB + bb];
      half2 a0 = half2(0.0h), a1 = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
        a0 = fma(v, as_type<half2>(y0[j]), a0);
        a1 = fma(v, as_type<half2>(y1[j]), a1);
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
template <typename C, uint S, uint NM, typename P>
inline float4 seg_dotm(P W, const threadgroup half2* xs, uint XST) {
  constexpr uint GB = C::GB, WPG = C::WPG;
  uint wv[WPG + 1];
  wv[0] = W[0];
  float acc[NM];
  _Pragma("clang loop unroll(full)")
  for (uint m = 0; m < NM; ++m) acc[m] = 0.0f;
  for (uint g = 0; g < 16 / GB; ++g) {
    _Pragma("clang loop unroll(full)")
    for (uint q = 1; q <= WPG; ++q) {
      uint wi = g * WPG + q;
      wv[q] = W[trellis_wrap<C>(wi) * S];
    }
    _Pragma("clang loop unroll(full)")
    for (uint bb = 0; bb < GB; ++bb) {
      half2 a[NM];
      _Pragma("clang loop unroll(full)")
      for (uint m = 0; m < NM; ++m) a[m] = half2(0.0h);
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 4; ++j) {
        uint t = bb * 8 + 2 * j;
        half2 v = trellis_pair<C>(trellis_win(wv, trellis_off<C>(t)), trellis_win(wv, trellis_off<C>(t + 1)));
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
template <typename C, uint S, typename P>
inline float4 seg_dotn(P W, const threadgroup half2* xs, uint XST, uint nm) {
  switch (nm) {
    case 1: return float4(seg_dot<C, S>(W, xs), 0.0f, 0.0f, 0.0f);
    case 2: return seg_dotm<C, S, 2>(W, xs, XST);
    case 3: return seg_dotm<C, S, 3>(W, xs, XST);
    default: return seg_dotm<C, S, 4>(W, xs, XST);
  }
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
              o = trellis_quad<TC_>(wd[fw][i][wq], wd[fw][i][wq + 1], bq & 31, 4 * F);                    \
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
  TRELLIS_SWITCH(te.f, NAX2_KLOOP(TC))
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
