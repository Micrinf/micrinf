// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Trellis-coded dense tensors (src/c8.rs): an 8-bit tail-biting trellis stream per 128-value segment (3INST with the
// C8 constants), one f32 scale per row, an input rotation x' = H (signs * x) per tensor (H the unnormalized Hadamard
// of size K). y_r = scale_r * sum_c CB[state_rc] x'_c. The lm_head stage-1 copy uses the same kernels with the 4-bit
// C5 codec. Words in the rows4 order of the expert parts ([N / 4][NW][4][K / 128], kernels/trellis.metal) or rows1
// ([N][K / 128][NW], row lookups).
//
// Header (src/c8.rs `header`): the trellis codec type (kCodec) and seg_dot (kLib), the engine helpers
// (engine_header.metal), the codec types C8C / S1C, then kC8Header below.
//
//   kC8Header      rotation (FWHT) of an input, the input functors (also in the prefill library)
//   kC8Dot         the segment dot (c8_seg) and the fused single-row GEMV row (decode library only)
//   kC8Mv          decode GEMV, rotation fused per threadgroup (plain / swiglu input)
//   kC8MvInject    out_proj / o_proj + hyper-connection inject
//   kC8HyperX      x' of the hyper-connection's down projection for R rows (rms of the streams fused)
//   kC8HyperUp     hyper-connection up + mix
//   kC8Rot         rotation of R input rows into device memory (x', for the multi-row and prefill kernels)
//   kC8MvN         GEMV of R rows of x' (verify / merged passes / MTP), per row bit-identical with kC8Mv
//   kC8Rows        rows1 rescoring rows (lm_head stage 2) of x', scattered into the logits
//   kC8MvNInject   kC8MvN of out_proj / o_proj + the inject of kC8MvInject (multi-row)
//   kC8HyperMix    the mix epilogue of kC8HyperUp on R rows of up = kC8MvN (multi-row hyper-connection)
//   kC8RowsM       lm_head stage 2 of R rows (candidate m of row m / MPR) into exact[m]
//   kC8Deq         a rows4 tensor dequantized to fp16 in the original domain (prefill: fp16 GEMMs on the input)
//   kPfC8Rot       prefill: x' of the chunk's rows for one or two tensors (row count from prm), kC8Nax's column order
//   kC8Nax         prefill: NAX GEMM of a rows4 tensor on x', W tiles decoded into threadgroup memory (MLX staged qmm)
//   kC8Can         kC8MvN / kC8MvNInject (FA 2, the canonical order) of R rows on the matrix units, bit-identical per row
//
// Every rotation is the FWHT of c8_fwht (spans 1, 2, 4, ... in f32, a + b / a - b: bit-identical with src/c8.rs
// `fwht`), the input rounded to fp16 after the sign, x' rounded to fp16. A GEMV row is the sum over its segments of
// c8_seg (template FA: the experts' fp16 blocks of 8, or f32 accumulation), lanes of a row reduced by xor shuffles.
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
// ===== kC8Mv
  // y[N] = W x (decode, one input row; rows N0 .. N - 1 are a second tensor with its own signs, concatenated: qkv + z,
  // shared gate + up). XF 0: x plain; 1: x = silu(gu[0:K]) * gu[K:2K] (shared expert down). Each threadgroup rotates
  // the input with its tensor's signs, then 8 simdgroups compute RP passes of 32 / L rows (L = min(K / 128, 32) lanes
  // per row). Grid (ceil(N / RT) * 256, 1, 1), RT = 8 RP (32 / L) rows per threadgroup (N0 % RT == 0),
  // threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS;
  static_assert(N0 % RT == 0 || N0 == N, "tensor split on a threadgroup boundary");
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const device char* sgn = (const device char*)sg_ + (row0 >= N0 ? K : 0);
  if (XF == 1) c8_rotate<K, 256>(c8_x_swiglu<K>{x}, sgn, xs, tmp, tid);
  else c8_rotate<K, 256>(c8_x_plain{x}, sgn, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc = c8_pair_row_dot<CK, N0, K, FA>(w, row, live, xs, lane);
    if (live && lane % L == 0) y[row] = half(acc * sc[row]);
  }
// ===== kC8MvInject
  // out_proj / o_proj with the hyper-connection inject epilogue (as kQmvInject): y = W x, hx[s N + r] = h0[s N + r] +
  // fp16(fp16(y[r]) * inj[s]) for the NS streams (hx may alias h0). Grid / threadgroup as kC8Mv (N0 = N).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS;
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  c8_rotate<K, 256>(c8_x_plain{x}, (const device char*)sg_, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc = c8_row_dot<DenseCodec<CK>, K, FA>(w, row, live, xs, lane);
    if (live && lane % L == 0) {
      half yv = half(acc * sc[row]);
      for (uint st = 0; st < NS; ++st) {
        half p = yv * inj[st];
        hx[st * N + row] = h0[st * N + row] + p;
      }
    }
  }
// ===== kC8HyperX
  // x' of a hyper-connection's down projection for R rows: the 8192-point FWHT of signs * hn (hn = rms(hx) per stream of 2048)
  // into xr [R][8192] fp16, 1 / rms into inv_out [R][4]. The spans across the streams come first (f32, every thread has
  // the 4 streams' values at its 8 places), so threadgroup (a, r) then makes the 2048 values of part a of row r
  // alone, with the spans inside a stream. Grid (4 * 256, R, 1), threadgroup (256, 1, 1).
  threadgroup float part[64];
  threadgroup float inv[4];
  threadgroup float tmp[2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint a = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  const device half* x = hx + size_t(r) * 8192;
  q4_hyper_inv<8>(x, part, inv, sg, lane);
  if (a == 0 && tid < 4) inv_out[r * 4 + tid] = inv[tid];
  const q4_x_hn xf{x, nw, inv};
  const device char* sgn = (const device char*)sg_;
  float v[8];
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 8; ++j) {
    const uint b = tid * 8 + j;
    float h[4];
    _Pragma("clang loop unroll(full)")
    for (uint s = 0; s < 4; ++s) h[s] = float(half(xf(s * 2048 + b))) * float(sgn[s * 2048 + b]);
    const float u0 = (a & 1) ? h[0] - h[1] : h[0] + h[1], u1 = (a & 1) ? h[2] - h[3] : h[2] + h[3];
    v[j] = (a & 2) ? u0 - u1 : u0 + u1;
  }
  c8_fwht<2048, 256>(v, tmp, tid);
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < 8; ++j) xr[size_t(r) * 8192 + a * 2048 + tid * 8 + j] = half(v[j]);
// ===== kC8HyperUp
  // hyper-connection up + mix (as kQmvHyperUp) for one token: the GEMV input w = t * sigmoid(t), t = dn / NS (K = 256
  // values, rotated per threadgroup); up = W w with the NS rows s H + c of channel c in one simdgroup; mixed[c] =
  // mean_s(sigmoid(fp16(up[s H + c])) * hn[s H + c]) (fp16 products, fp16 sum from 0 in stream order, * 1 / NS) with
  // hn = fp16(hx / rms * (1 + nw)) from inv (kC8HyperX's 1/rms); COMB: inj[s] = 2 sigmoid(bi[s] / NS).
  // A simdgroup: 32 / L rows = 32 / (L NS) channels; a threadgroup 8 RP simdgroup passes. Grid (ceil(H / CT) * 256, 1,
  // 1), CT = 8 RP 32 / (L NS) channels per threadgroup, threadgroup (256, 1, 1).
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, CPS = RPS / NS, CT = 8 * RP * CPS;
  static_assert(CPS * NS == RPS, "whole channels per simdgroup");
  threadgroup half2 xs[S * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  if (COMB && threadgroup_position_in_grid.x == 0 && tid < NS) {
    half t = bi[tid] / half(NS);
    inj[tid] = half(2) * q4_sigmoid(t);
  }
  c8_rotate<K, 256>(c8_x_hyper_act<NS>{dn}, (const device char*)sg_, xs, tmp, tid);
  for (uint pass = 0; pass < RP; ++pass) {
    // simdgroup row j = lane / L: channel c = c0 + j / NS, stream s = j % NS, weight row s H + c
    const uint j = lane / L, s = j % NS;
    const uint c = (threadgroup_position_in_grid.x * 8 * RP + pass * 8 + sg) * CPS + j / NS;
    const bool live = c < H;
    const uint row = s * H + c;
    float acc = c8_row_dot<DenseCodec<CK>, K, FA>(w, row, live, xs, lane);
    half p = 0;
    if (live) {
      float n = float(hx[row]) * inv[s];
      half hn = static_cast<half>(n * (1.0f + float(nw[row])));
      p = q4_sigmoid(static_cast<half>(acc * sc[row])) * hn;
    }
    // stream s's product sits on lane (j0 + s) L of the channel's first row j0 = j - s: sum in stream order
    half a = 0;
    for (uint t = 0; t < NS; ++t) {
      half q = simd_shuffle(p, ushort((j - s + t) * L));
      a = q + a;
    }
    if (live && s == 0 && lane % L == 0) mixed[c] = a * half(1.0f / NS);
  }
// ===== kC8Rot
  // x' = H (signs * x) of R input rows into xr [R][NT][K] fp16 (tensor t of NT with signs sg_ + t K): one threadgroup
  // per (tensor, row) = grid (NT * 256, R, 1), threadgroup (256, 1, 1). XF 0: x[r K + i]; 1: swiglu of gu [R][2 K];
  // 2: hn of hx [R][K] (K = 4 * 2048: rms per stream of 2048, 1/rms into inv_out [R][4]); 3: hyper act of dn [R][K].
  // The rotation of the decode kernels (c8_rotate), so x' is bit-identical with theirs.
  threadgroup half2 xs[(K / 128) * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  threadgroup float part[64];
  threadgroup float inv[4];
  const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint t = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  const device char* sgn = (const device char*)sg_ + t * K;
  if (XF == 0) c8_rotate<K, 256>(c8_x_plain{x + size_t(r) * K}, sgn, xs, tmp, tid);
  else if (XF == 1) c8_rotate<K, 256>(c8_x_swiglu<K>{x + size_t(r) * 2 * K}, sgn, xs, tmp, tid);
  else if (XF == 2) {
    q4_hyper_inv<8>(x + size_t(r) * K, part, inv, sg, lane);
    if (t == 0 && tid < 4) inv_out[r * 4 + tid] = inv[tid];
    c8_rotate<K, 256>(q4_x_hn{x + size_t(r) * K, nw, inv}, sgn, xs, tmp, tid);
  } else c8_rotate<K, 256>(c8_x_hyper_act<4>{x + size_t(r) * K}, sgn, xs, tmp, tid);
  device half* o = xr + (size_t(r) * NT + t) * K;
  const threadgroup half* xh = (const threadgroup half*)xs;
  for (uint i = tid; i < K; i += 256) {
    uint p = i / 2;
    o[i] = xh[2 * ((p / 64) * 65 + p % 64) + (i & 1)];
  }
// ===== kC8MvN
  // y[R][N] = W x'_r for the R rows of x' (xr [R][NT][K]: rows N0 .. N - 1 read tensor 1's x'), one weight decode for
  // all rows per segment pass; per row bit-identical with kC8Mv (any R: the same arithmetic per row). Grid /
  // threadgroup as kC8Mv.
  // CK 0: the C8 codec; 1: the lm_head stage-1 codec (S1C, 4 bits, C5 constants); else the bits per weight, a fused pair
  // of two rates: the second's shifted left by 4 (c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, L = S < 32 ? S : 32, RPS = 32 / L, RT = 8 * RP * RPS, NT = N0 < N ? 2 : 1;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const uint part = row0 >= N0 ? 1 : 0;
  const uint gl = lane % L;
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc[R];
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) acc[m] = 0.0f;
    if (live) {
      if (B2 == 0 || part == 0) {
        c8_mvn_row<CC, S, L, R, FA, NT, K>(c8_row4<CC::NW, S>(w, row), gl, xr + part * K, acc);
      } else {
        using C2 = DenseCodec<B2>;
        c8_mvn_row<C2, S, L, R, FA, NT, K>(c8_row4<C2::NW, S>(w + size_t(N0) * S * CC::NW, row - N0), gl, xr + part * K, acc);
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) {
      float v = acc[m];
      _Pragma("clang loop unroll(full)")
      for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
      if (live && gl == 0) y[m * N + row] = half(v * sc[row]);
    }
  }
// ===== kC8Rows
  // lm_head stage 2: the exact logits of the M candidate rows idx[] from the rows1 tensor (row r: segs K / 128 of NW
  // words), x' = xr [K] (kC8Rot), scattered into logits[row]. One simdgroup per candidate: lane = segment group as
  // c8_row_dot (L = min(K / 128, 32) lanes per row, 32 / L rows per simdgroup). Grid (ceil(M / (8 32 / L)) * 256, 1,
  // 1), threadgroup (256, 1, 1).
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
// ===== kC8Deq
  // W[N][K] fp16 = (CB[state] * scale) H diag(signs) of a rows4 C8 tensor (rows N0 .. N - 1: a second tensor with the
  // signs K further on): row r = signs * H (value * scale), f32 then one fp16 rounding (bit-identical with c8.rs
  // `embed_row`). One threadgroup of 256 per row: grid (N * 256, 1, 1), threadgroup (256, 1, 1).
  // (CK: the bits per weight; a fused pair of two rates: the second's shifted left by 4, see c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, V = K / 256;
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
  const device char* sgn = (const device char*)sg_ + (row >= N0 ? K : 0);
  const float scl = sc[row];
  float v[V];
  if (B2 == 0 || row < N0) {
    c8_deq_vals<CC, S, V>(c8_row4<CC::NW, S>(w, row), scl, tid, v);
  } else {
    using C2 = DenseCodec<B2>;
    c8_deq_vals<C2, S, V>(c8_row4<C2::NW, S>(w + size_t(N0) * S * CC::NW, row - N0), scl, tid, v);
  }
  c8_fwht<K, 256>(v, tmp, tid);
  _Pragma("clang loop unroll(full)")
  for (uint j = 0; j < V; ++j) {
    const uint i = tid * V + j;
    out[size_t(row) * K + i] = half(v[j] * float(sgn[i]));
  }
// ===== kC8MvNInject
  // kC8MvN (one tensor, N0 = N) with the inject epilogue of kC8MvInject per row m: hx[m][s N + r] = h0[m][s N + r] +
  // fp16(fp16(y) * inj[m][s]) (hx may alias h0); per row bit-identical with kC8MvInject. Grid / threadgroup as kC8Mv.
  constexpr uint S = K / 128, L = S < 32 ? S : 32, SPL = S / L, RPS = 32 / L, RT = 8 * RP * RPS;
  const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint row0 = threadgroup_position_in_grid.x * RT;
  const uint gl = lane % L;
  for (uint pass = 0; pass < RP; ++pass) {
    const uint row = row0 + (pass * 8 + sg) * RPS + lane / L;
    const bool live = row < N;
    float acc[R];
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) acc[m] = 0.0f;
    if (live) {
      const device uint* W = c8_row4<DenseCodec<CK>::NW, S>(w, row);
      _Pragma("clang loop unroll(full)")
      for (uint q = 0; q < SPL; ++q) {
        const uint g = gl + q * L;
        float a[R];
        c8_segn<DenseCodec<CK>, 4 * S, R, FA>(W + g, c8_xs_dev{(const device half2*)xr + g * 64, K / 2}, a);
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < R; ++m) acc[m] += a[m];
      }
    }
    _Pragma("clang loop unroll(full)")
    for (uint m = 0; m < R; ++m) {
      float v = acc[m];
      _Pragma("clang loop unroll(full)")
      for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, ushort(o));
      if (live && gl == 0) {
        half yv = half(v * sc[row]);
        for (uint st = 0; st < NS; ++st) {
          half p = yv * inj[m * NS + st];
          hx[(m * NS + st) * N + row] = h0[(m * NS + st) * N + row] + p;
        }
      }
    }
  }
// ===== kC8HyperMix
  // The mix of kC8HyperUp for R rows from up = kC8MvN of the hyper up tensor (fp16 [R][NS H]): mixed[m][c] =
  // mean_s(sigmoid(up[m][s H + c]) * hn), hn = fp16(hx[m][s H + c] * inv[m][s] * (1 + nw[s H + c])); COMB: inj[m][s] =
  // 2 sigmoid(bi[m][s] / NS). Per row bit-identical with kC8HyperUp. Grid (H, R, 1), threadgroup (256, 1, 1).
  const uint c = thread_position_in_grid.x, m = thread_position_in_grid.y;
  if (COMB && c < NS) {
    half t = bi[m * NS + c] / half(NS);
    inj[m * NS + c] = half(2) * q4_sigmoid(t);
  }
  half a = 0;
  for (uint s = 0; s < NS; ++s) {
    const uint row = s * H + c;
    float n = float(hx[m * NS * H + row]) * inv[m * 4 + s];
    half hn = static_cast<half>(n * (1.0f + float(nw[row])));
    half p = q4_sigmoid(up[m * NS * H + row]) * hn;
    a = p + a;
  }
  mixed[m * H + c] = a * half(1.0f / NS);
// ===== kC8RowsM
  // lm_head stage 2 of R rows: exact[m] = the logit of candidate row idx[m] of row m / MPR (x' at xr + (m / MPR) XS),
  // kC8Rows' arithmetic. Grid (ceil(M / (8 32 / L)) * 256, 1, 1), threadgroup (256, 1, 1).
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
// ===== kPfC8Rot
  // x' = H (signs * x) of rows r < prm[0] of x [rows][K] for NT tensors (tensor t: signs sg_ + t K) into xr
  // [rows][NT][K]: kC8Rot XF 0's arithmetic, columns in kC8Nax's K block order (column blk 64 + q holds x' column
  // (sb SB + q / (4 QB)) 128 + qq 4 QB + q % (4 QB)). Grid (NT * 256, rows, 1), threadgroup (256, 1, 1).
  threadgroup half2 xs[(K / 128) * 65];
  threadgroup float tmp[K < 2048 ? K : 2048];
  const uint tid = thread_position_in_threadgroup.x, t = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
  if (int(r) >= prm[0]) return;
  c8_rotate<K, 256>(c8_x_plain{x + size_t(r) * K}, (const device char*)sg_ + t * K, xs, tmp, tid);
  device half* o = xr + (size_t(r) * NT + t) * K;
  const threadgroup half* xh = (const threadgroup half*)xs;
  constexpr uint S = K / 128, SB = S < 16 ? S : 16, QB = 16 / SB, NQQ = 32 / QB;
  for (uint i = tid; i < K; i += 256) {
    const uint blk = i / 64, q = i % 64;
    const uint c = ((blk / NQQ) * SB + q / (4 * QB)) * 128 + (blk % NQQ) * 4 * QB + q % (4 * QB);
    uint p = c / 2;
    o[i] = xh[2 * ((p / 64) * 65 + p % 64) + (c & 1)];
  }
// ===== kC8Nax
  // Prefill GEMM of one trellis dense tensor (C8 codec, rows4) of N rows over the chunk's rows: y[t][n0 + r] =
  // scale[r] sum_k W[r][k] x'[t][k], x' = H (signs * x) from kPfC8Rot (row t at x + t XS, columns in the K block
  // order below), f32 accumulation in the NAX MMA, the row scale after it (not bit-identical with kC8Deq + an fp16
  // GEMM). The structure of MLX's staged qmm (kPfQ8Gemm): the W tile staged in threadgroup memory (double-buffered),
  // NSG simdgroups of SM = BM / NSG tokens each, x' fragments straight from device memory one block ahead.
  // C8: state t of a segment is the 16-bit window at bit 8 t, a quad of 4 states = one word + 16 bits of the next.
  // K block (64 columns) blk = SB segments x QB quads (SB = min(16, S), QB = 16 / SB, NQQ = 32 / QB; sb = blk / NQQ,
  // qq = blk % NQQ): column sl 4 QB + t of the block = segment sb SB + sl, state qq 4 QB + t. Per block every thread
  // decodes groups of 4 consecutive segments of a row (one 16-byte load per word; fetched before the MMA of the block
  // ahead, decoded and stored after it, like MLX's loader) into Ws [BN][64 + 8]. Output row stride YS (a fused pair's
  // second tensor: y bound at its column offset). Rows of the chunk prm[0]. Grid ((N / BN) * 32 NSG, ceil(rows /
  // BM), 1), threadgroup (32 NSG, 1, 1).
  constexpr uint S = C / 128, NBLK = C / 64, NTH = 32 * NSG, SB = S < 16 ? S : 16, QB = 16 / SB, NQQ = 32 / QB;
  constexpr uint NGR = BN * SB / 4, UG = (NGR + NTH - 1) / NTH, SL = BN / 16, SM = BM / NSG, TM = SM / 16, LDW = 64 + 8, TS = BN * LDW;
  constexpr uint NW = C8C::NW;
  static_assert(C8C::NB == 1024 && NW == 32, "the C8 codec (8-bit states)");
  static_assert(S % 4 == 0 && SB * QB == 16 && SL * 16 == BN && SL % 2 == 0 && TM * 16 * NSG == BM &&
                NGR % 32 == 0 && (NGR % NTH == 0 || NGR < NTH), "tile shape");
  threadgroup half Ws[2 * TS];
  const uint n0 = threadgroup_position_in_grid.x * BN;
  const int row0 = int(threadgroup_position_in_grid.y * BM), nr = min(int(BM), prm[0] - row0);
  if (nr <= 0) return;
  const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
  const short2 cc = BaseNAXFrag::get_coord();
  const uint fn = cc.x, fm = cc.y;
  const int sm = int(sg * SM);
  const bool act = sm < nr;                            // this simdgroup has tokens
  // x' (block order) of tokens row0 + sm + m 16 + fm (+ 8), columns fn .. fn + 3 of every fragment (rows past the
  // chunk clamped)
  const device half* xp[TM][2];
  STEEL_PRAGMA_UNROLL
  for (uint m = 0; m < TM; ++m)
    STEEL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      int r = min(sm + int(m * 16 + fm + 8 * i), nr - 1);
      xp[m][i] = x + size_t(row0 + r) * XS + fn;
    }
  half4 ac[4][TM][2], an[4][TM][2];
  auto xload = [&](uint blk) {                         // block blk, fragment f: columns blk 64 + f 16 + fn .. + 3
    const uint base = blk * 64;
    STEEL_PRAGMA_UNROLL
    for (uint f = 0; f < 4; ++f)
      STEEL_PRAGMA_UNROLL
      for (uint m = 0; m < TM; ++m)
        STEEL_PRAGMA_UNROLL
        for (uint i = 0; i < 2; ++i) an[f][m][i] = *((const device half4*)(xp[m][i] + base + 16 * f));
  };
  // decode units: group e = tid + NTH u (u < UG): row e / (SB / 4) of the tile, segments 4 (e % (SB / 4)) .. + 3 of
  // the block's run (one 16-byte load per word index)
  const device uint4* wu[UG];
  STEEL_PRAGMA_UNROLL
  for (uint u = 0; u < UG; ++u) {
    const uint e = min(tid + NTH * u, NGR - 1), row = n0 + e / (SB / 4);
    wu[u] = (const device uint4*)(w + ((row >> 2) * NW * 4 + (row & 3)) * S + 4 * (e % (SB / 4)));
  }
  // words qq QB .. qq QB + QB of block blk (within a segment run the last word carries over)
  uint4 wv[UG][QB + 1];
  auto wfetch = [&](uint blk) {
    const uint sb = blk / NQQ, qq = blk % NQQ;
    STEEL_PRAGMA_UNROLL
    for (uint u = 0; u < UG; ++u) {
      if (NGR < NTH && tid >= NGR) break;
      if (qq == 0) {
        wv[u][0] = wu[u][sb * SB / 4];
      } else {
        wv[u][0] = wv[u][QB];
      }
      STEEL_PRAGMA_UNROLL
      for (uint j = 1; j <= QB; ++j) {
        const uint wi = (qq * QB + j) % NW;
        wv[u][j] = wu[u][(sb * SB + wi * 4 * S) / 4];
      }
    }
  };
  auto wstore = [&](uint buf) {
    STEEL_PRAGMA_UNROLL
    for (uint u = 0; u < UG; ++u) {
      const uint e = tid + NTH * u;
      if (NGR < NTH && e >= NGR) break;
      threadgroup half* d = Ws + buf * TS + (e / (SB / 4)) * LDW + (e % (SB / 4)) * 16 * QB;
      STEEL_PRAGMA_UNROLL
      for (uint c = 0; c < 4; ++c)
        STEEL_PRAGMA_UNROLL
        for (uint j = 0; j < QB; ++j)
          *((threadgroup half4*)(d + c * 4 * QB + 4 * j)) = trellis_quad<C8C>(wv[u][j][c], wv[u][j + 1][c], 0, 0);
    }
  };
  NAXTile<float, TM, SL> Dt;
  Dt.clear();
  wfetch(0);
  wstore(0);
  if (act) {
    xload(0);
    STEEL_PRAGMA_UNROLL
    for (uint f = 0; f < 4; ++f)
      STEEL_PRAGMA_UNROLL
      for (uint m = 0; m < TM; ++m) {
        ac[f][m][0] = an[f][m][0];
        ac[f][m][1] = an[f][m][1];
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint blk = 0; blk < NBLK; ++blk) {
    const bool more = blk + 1 < NBLK;
    const uint buf = blk & 1;
    if (more && act) xload(blk + 1);
    if (more) wfetch(blk + 1);
    if (act) {
      const threadgroup half* ws = Ws + buf * TS + fm * LDW + fn;
      STEEL_PRAGMA_UNROLL
      for (uint f = 0; f < 4; ++f) {
        STEEL_PRAGMA_UNROLL
        for (uint j = 0; j < SL; j += 2) {
          const threadgroup half* p0 = ws + (j * 16) * LDW + f * 16;
          const threadgroup half* p1 = p0 + 16 * LDW;
          typename BaseNAXFrag::template dtype_frag_t<half> b0, b1;
          STEEL_PRAGMA_UNROLL
          for (uint h = 0; h < 2; ++h) {
            const half4 u0 = *((const threadgroup half4*)(p0 + h * 8 * LDW));
            const half4 u1 = *((const threadgroup half4*)(p1 + h * 8 * LDW));
            STEEL_PRAGMA_UNROLL
            for (uint c = 0; c < 4; ++c) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (uint m = 0; m < TM; ++m) {
            typename BaseNAXFrag::template dtype_frag_t<half> a;
            STEEL_PRAGMA_UNROLL
            for (uint c = 0; c < 4; ++c) {
              a[c] = ac[f][m][0][c];
              a[4 + c] = ac[f][m][1][c];
            }
            BaseNAXFrag::mma(Dt.frag_at(m, j), Dt.frag_at(m, j + 1), a, metal::bool_constant<false>{}, b0, b1,
                             metal::bool_constant<true>{});
          }
        }
      }
    }
    if (more && act)
      STEEL_PRAGMA_UNROLL
      for (uint f = 0; f < 4; ++f)
        STEEL_PRAGMA_UNROLL
        for (uint m = 0; m < TM; ++m) {
          ac[f][m][0] = an[f][m][0];
          ac[f][m][1] = an[f][m][1];
        }
    if (more) wstore((blk + 1) & 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!act) return;
  // epilogue: D [tokens][rows] * row scale -> y (4 consecutive outputs per lane and fragment row)
  STEEL_PRAGMA_UNROLL
  for (uint j = 0; j < SL; ++j) {
    const float4 scl = *((const device float4*)(sc + n0 + j * 16 + fn));
    STEEL_PRAGMA_UNROLL
    for (uint m = 0; m < TM; ++m) {
      auto fr = Dt.frag_at(m, j);
      STEEL_PRAGMA_UNROLL
      for (uint i = 0; i < 2; ++i) {
        const int t = sm + int(m * 16 + fm + 8 * i);
        if (t < nr) {
          half4 o = half4(fr[i * 4] * scl[0], fr[i * 4 + 1] * scl[1], fr[i * 4 + 2] * scl[2], fr[i * 4 + 3] * scl[3]);
          *((device half4*)(y + size_t(row0 + t) * YS + n0 + j * 16 + fn)) = o;
        }
      }
    }
  }
// ===== kC8Can
  // A1: kC8MvN (EPI 0) / kC8MvNInject (EPI 1, NS streams) with FA 2 for R = nr[0] rows of x' (xr [R][NT][K], rows
  // N0 .. N - 1 read tensor 1) on the neural accelerators, every (row, output) bit-identical with the ALU kernels
  // (whatever R is). Threadgroup = 16 outputs (n0 = 16 y) x 16 rows (m0 = 16 z) with NSG = min(L, 8) simdgroups:
  // simdgroup s forms the sums of the lane groups gl = s + k NSG (k < L / NSG) as kC8MvN's lane gl does (its segments
  // g = gl + q L added in q order from 0; xcan_seg's segment sums = seg_canon's), then the butterfly steps d = L / 2 ..
  // NSG among its own lane groups; the steps d = NSG / 2 .. 1 over the NSG partials in threadgroup memory (lane gl = 0's
  // result). Output rows past N (N % 16 != 0) read row N - 1 and are not stored.
  // Grid (32 NSG, ceil(N / 16), ceil(R / 16)), threadgroup (32 NSG, 1, 1); N0 % 16 == 0.
  // (CK: the bits per weight; a fused pair of two rates: the second's shifted left by 4, see c8_pair_row_dot)
  using CC = DenseCodec<CK & 15u>;
  constexpr uint B2 = CK >> 4;
  constexpr uint S = K / 128, L = S < 32 ? S : 32, NSG = L < 8 ? L : 8, KPS = L / NSG;
  constexpr uint NT = N0 < N ? 2 : 1;
  threadgroup float part[NSG * 256];
  const uint lane = thread_index_in_simdgroup, s = simdgroup_index_in_threadgroup;
  const uint qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), j = (qid & 2) | (lane & 1);
  const uint n0 = threadgroup_position_in_grid.y * 16, m0 = threadgroup_position_in_grid.z * 16;
  const uint nm = uint(min(16, nr[0] - int(m0)));
  const uint pt = n0 >= N0 ? 1 : 0;
  const device half* x0 = xr + size_t(m0 + min(fm, nm - 1)) * NT * K + pt * K + 32 * j;
  const device half* x1 = xr + size_t(m0 + min(fm + 8, nm - 1)) * NT * K + pt * K + 32 * j;
  float v[KPS][8];
  if (B2 == 0 || pt == 0) {
    const device uint* wa = c8_row4<CC::NW, S>(w, min(n0 + fm, uint(N) - 1));
    const device uint* wb = c8_row4<CC::NW, S>(w, min(n0 + fm + 8, uint(N) - 1));
    xcan_row_sums<CC, S, L, NSG, KPS>(wa, wb, j, s, x0, x1, &v[0][0]);
  } else {
    // the second tensor of a pair of two rates: its rows start N0 S NW words on
    using C2 = DenseCodec<B2>;
    const device uint* w2 = w + size_t(N0) * S * CC::NW;
    const device uint* wa = c8_row4<C2::NW, S>(w2, min(n0 + fm, uint(N) - 1) - N0);
    const device uint* wb = c8_row4<C2::NW, S>(w2, min(n0 + fm + 8, uint(N) - 1) - N0);
    xcan_row_sums<C2, S, L, NSG, KPS>(wa, wb, j, s, x0, x1, &v[0][0]);
  }
  _Pragma("clang loop unroll(full)")
  for (uint dd = KPS / 2; dd > 0; dd >>= 1) {
    float nv[KPS][8];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < KPS; ++k)
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) nv[k][i] = v[k][i] + v[k ^ dd][i];
    _Pragma("clang loop unroll(full)")
    for (uint k = 0; k < KPS; ++k)
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 8; ++i) v[k][i] = nv[k][i];
  }
  // destination of lane (fm, j): outputs fm, fm + 8 x rows 4 j .. 4 j + 3
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < 2; ++i)
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < 4; ++q) part[s * 256 + (fm + 8 * i) * 16 + 4 * j + q] = v[0][i * 4 + q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = thread_position_in_threadgroup.x; e < 256; e += 32 * NSG) {
    const uint r = n0 + e / 16, m = m0 + e % 16;
    if (e % 16 >= nm || r >= uint(N)) continue;
    float pv[NSG];
    _Pragma("clang loop unroll(full)")
    for (uint q = 0; q < NSG; ++q) pv[q] = part[q * 256 + e];
    xcan_butterfly<NSG>(pv);
    const half yv = half(pv[0] * sc[r]);
    if (EPI == 0) {
      y[size_t(m) * N + r] = yv;
    } else {
      for (uint st = 0; st < NS; ++st) {
        half p = yv * inj[m * NS + st];
        y[(size_t(m) * NS + st) * N + r] = h0[(size_t(m) * NS + st) * N + r] + p;
      }
    }
  }
