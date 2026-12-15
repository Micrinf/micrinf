// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: hadamard.h (hadamard_n), steel/gemm/kernels/steel_gemm_thin_nax.h (gemm_thin_nax), softmax.h)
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
// Prefill glue for S > 1 rows (the reference Model::hidden with S > 1): the element-wise and small
// stages between the prefill GEMMs, each reproducing the MLX op sequence of the MLX reference with every fp16 rounding
// kept (the decode kernels of misc.metal / qmv.metal applied per row), plus the GPU-side routed-expert tiles and MLX's
// gemm_thin_nax. MLX-style bodies wrapped by src/prefill/kernels.rs (library header: kNaxHeader, the engine header
// (q4_* helpers), kPfHeader). prm int [1] = S (rows) unless noted.
//
// ===== kPfGlueHeader
// MLX hadamard_n (hadamard.h) on a threadgroup buffer already loaded with the N values of one row: log2(N) / 4 radix-16
// stages then the final radix, float butterflies, rounding to half after every stage. i = thread index (N / 16 threads).
template <short N>
inline void pf_hadamard_tg(threadgroup half* buf, short i) {
  constexpr short max_radix = 16;
  constexpr short num_threads = N / max_radix;
  constexpr short logN = __builtin_ctz(N), logR = 4;
  constexpr short num_steps = logN / logR;
  constexpr short logFinal = logN % logR;
  constexpr short final_radix = 1 << logFinal;
  float xr[max_radix];
  short h = 1;
  for (short s = 0; s < num_steps; s++) {
    short k = i & (h - 1);
    short j = ((i - k) << logR) + k;
    for (short r = 0; r < max_radix; r++) xr[r] = buf[j + h * r];
    q4_radix<max_radix>(xr);
    for (short r = 0; r < max_radix; r++) buf[j + h * r] = half(xr[r]);
    h <<= logR;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (final_radix > 1) {
    for (int t = 0; t < max_radix / final_radix; t++) {
      short index = i + t * num_threads;
      short k = index & (h - 1);
      short j = ((index - k) << logFinal) + k;
      for (short r = 0; r < final_radix; r++) xr[r] = buf[j + h * r];
      q4_radix<final_radix>(xr);
      for (short r = 0; r < final_radix; r++) buf[j + h * r] = half(xr[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// MLX hadamard_n (the radix-16 stages, then the final radix; float butterflies, half rounding after every stage) of
// one row held by one simdgroup in registers: lane l holds the V = N / 32 consecutive values l V .. l V + V - 1.
// Butterflies across lanes use simd_shuffle_xor; every butterfly is the same float a + b / a - b (a = the lower index)
// as q4_radix, in the same stage order, so the result equals pf_hadamard_tg bit for bit. N = 512 or 2048.
inline void pf_bfly_lane(thread float& v, ushort lane, ushort m) {
  float p = simd_shuffle_xor(v, m);
  v = (lane & m) ? p - v : v + p;
}
template <short V>
inline void pf_round(thread float* v) {
  for (short i = 0; i < V; i++) v[i] = float(half(v[i]));
}
template <short N>
inline void pf_hadamard_sg(thread float* v, ushort lane) {
  constexpr short V = N / 32;
  static_assert(N == 512 || N == 2048, "layouts below");
  // stage 1 (h = 1): groups of 16 consecutive values, in registers
  for (short g = 0; g < V / 16; g++) q4_radix<16>(v + 16 * g);
  pf_round<V>(v);
  if (N == 512) {
    // stage 2 (h = 16): value 256 b + 16 r + k sits in lane 16 b + r, register k: r = lane bits 0..3
    for (short i = 0; i < V; i++)
      for (ushort m = 1; m < 16; m <<= 1) pf_bfly_lane(v[i], lane, m);
    pf_round<V>(v);
    // final radix 2 (h = 256): value 256 r + k in lane 16 r + k / 16
    for (short i = 0; i < V; i++) pf_bfly_lane(v[i], lane, 16);
    pf_round<V>(v);
  } else {
    // stage 2 (h = 16): value 256 b + 16 r + k sits in lane 4 b + r / 4, register 16 (r % 4) + k: r bits 0, 1 are
    // register groups, r bits 2, 3 lane bits 0, 1
    for (short k = 0; k < 16; k++) {
      for (short hh = 1; hh < 4; hh <<= 1)
        for (short g = 0; g < 4; g++)
          if (!(g & hh)) {
            float a = v[16 * g + k], b = v[16 * (g + hh) + k];
            v[16 * g + k] = a + b;
            v[16 * (g + hh) + k] = a - b;
          }
    }
    for (short i = 0; i < V; i++) {
      pf_bfly_lane(v[i], lane, 1);
      pf_bfly_lane(v[i], lane, 2);
    }
    pf_round<V>(v);
    // final radix 8 (h = 256): value 256 r + k in lane 4 r + k / 64: r = lane bits 2..4
    for (short i = 0; i < V; i++) {
      pf_bfly_lane(v[i], lane, 4);
      pf_bfly_lane(v[i], lane, 8);
      pf_bfly_lane(v[i], lane, 16);
    }
    pf_round<V>(v);
  }
}

// ===== kPfHyperAct
  // Hyper-connection mixing weights input (reference Model::hyper): a = silu(dn / NS) = t * sigmoid(t), t = dn / NS (fp16
  // ops). dn, a half [S, D]. Grid (D, S, 1).
  uint i = thread_position_in_grid.y * D + thread_position_in_grid.x;
  half t = dn[i] / half(NS);
  a[i] = t * q4_sigmoid(t);

// ===== kPfHyperMix
  // mixed[s, c] = mean_r(sigmoid(up[s, r H + c]) * hn[s, r H + c]) (fp16 products, fp16 sum from 0 in stream order, then
  // * fp16(1 / NS): MLX mean), as kQmvHyperUp per row. COMB: inj[s, r] = 2 * sigmoid(bi[s, r] / NS) (fp16 ops).
  // up, hn half [S, NS H], bi half [S, NS], mixed half [S, H], inj half [S, NS]. Grid (H, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const device half* u = up + size_t(s) * NS * H + c;
  const device half* h = hn + size_t(s) * NS * H + c;
  half acc = 0;
  for (int r = 0; r < NS; r++) {
    half p = q4_sigmoid(u[r * H]) * h[r * H];
    acc = p + acc;
  }
  mixed[size_t(s) * H + c] = acc * half(1.0f / NS);
  if (COMB && c < NS) {
    half t = bi[s * NS + c] / half(NS);
    inj[s * NS + c] = half(2) * q4_sigmoid(t);
  }

// ===== kPfInject
  // hx[s, r H + c] = hx[s, r H + c] + fp16(y[s, c] * inj[s, r]) (reference Model::hidden: h0 + y * inj, fp16 product then
  // sum). y half [S, H], inj half [S, NS], hx half [S, NS H] in place. Grid (H, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  half yv = y[size_t(s) * H + c];
  for (int r = 0; r < NS; r++) {
    half p = yv * inj[s * NS + r];
    size_t o = (size_t(s) * NS + r) * H + c;
    hx[o] = hx[o] + p;
  }

// ===== kPfPleGate
  // PLE gate (reference Model::ple) for row s, stream r: kPleGate per row (MLX row reduce of 2048 float products by 512
  // threads: row_reduce_simple / looped have the same per-row order). kn, qn half [S, NS H], val half [S, H], sq float
  // [1] = sqrt(H); gv half [S, NS H]. Grid (NS * 512, S, 1), threadgroup (512, 1, 1).
  threadgroup float shared_vals[32];
  threadgroup float gsh[1];
  uint r = threadgroup_position_in_grid.x, s = threadgroup_position_in_grid.y, lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sgid = simdgroup_index_in_threadgroup;
  size_t ro = (size_t(s) * NS + r) * H;
  const device half* a = kn + ro + lid * 4;
  const device half* c = qn + ro + lid * 4;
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
  for (uint i = lid; i < H; i += 512) gv[ro + i] = static_cast<half>(sgm * float(val[size_t(s) * H + i]));

// ===== kPfPleConv
  // PLE short convolution + residual for S rows (kPleConv per row; reference Model::ple, ngram 3, kernel 4): cin = [st (9
  // rows); gvn (S rows)], cv[s, c] = fp16(sum_j w[c, j] cin[s + 3 j][c]) (float, j order), hx[s, c] += gv[s, c] +
  // silu(cv) (fp16 ops); nst = the last 9 rows of cin (must not alias st). Grid (HC, S, 1).
  uint c = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const int S = prm[0];
  auto at = [&](int i) -> half { return i < 9 ? st[size_t(i) * HC + c] : gvn[size_t(i - 9) * HC + c]; };
  half r0 = at(s), r3 = at(s + 3), r6 = at(s + 6), r9 = at(s + 9);
  float acc = float(cw[c * 4 + 0]) * float(r0);
  acc = acc + float(cw[c * 4 + 1]) * float(r3);
  acc = acc + float(cw[c * 4 + 2]) * float(r6);
  acc = acc + float(cw[c * 4 + 3]) * float(r9);
  half cv = static_cast<half>(acc);
  size_t o = size_t(s) * HC + c;
  half ov = gv[o] + q4_silu(cv);
  hx[o] = hx[o] + ov;
  if (int(s) < 9) {
    for (int j = s; j < 9; j += S) nst[size_t(j) * HC + c] = at(S + j);
  }

// ===== kPfRouter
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

// ===== kPfMoeTiles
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

// ===== kPfMoeHad
  // Routed-expert input rows (reference routed_prefill_banks: xh = hadamard_transform(x * sgn), then take): xh[s] =
  // H(x[s] * sgn) (fp16 product, MLX hadamard_n<half, 2048, 16, 4>, scale 1) once per token row s < prm[0];
  // kGroupedNax2 (XIND) reads the rows of each tile through tok. One simdgroup per row (pf_hadamard_sg). x, xh half
  // [S, H]. Grid (128, ceil(S / 4), 1), threadgroup (128, 1, 1).
  constexpr short N = 2048, V = N / 32;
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

// ===== kPfMoeAct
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

// ===== kPfSwiglu
  // a[s, i] = silu(gu[s, i]) * gu[s, I + i] (fp16 ops; shared / FP16 expert). gu half [S, 2 I], a half [S, I].
  // Grid (I, S, 1).
  uint i = thread_position_in_grid.x, s = thread_position_in_grid.y;
  const device half* g = gu + size_t(s) * 2 * I;
  a[size_t(s) * I + i] = q4_silu(g[i]) * g[I + i];

// ===== kPfMoeCombine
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

// ===== kPfInjectRms
  // kPfInject followed by kRms of the next hyper-connection (pf_rms AXIS = XS = YS = H, WR = NS) in one pass: row =
  // (token s, stream r): hx[s, r H + c] = hx + fp16(y[s, c] * inj[s, r]) (fp16 ops), written back, and hn = Model::rms
  // of the new row with weight w[r H ..] (kRms arithmetic and reduction order: 4 values per thread, simd_sum, 16
  // simdgroups). y half [S, H], inj half [S, NS], hx half [S, NS H] in place, w half [NS H], hn half [S, NS H].
  // Grid (512 * S * NS, 1, 1), threadgroup (512, 1, 1).
  constexpr int NR = 4;
  static_assert(H == 512 * NR, "512 threads x 4 values");
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  const uint lid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.x;
  const uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const uint s = row / NS, r = row % NS;
  float acc = 0;
  float thread_x[NR];
  device half* xr = hx + size_t(row) * H + lid * NR;
  const device half* yr = y + size_t(s) * H + lid * NR;
  const half iv = inj[s * NS + r];
  for (int i = 0; i < NR; i++) {
    half p = yr[i] * iv;
    half nv = xr[i] + p;
    xr[i] = nv;
    thread_x[i] = nv;
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) local_inv_mean[0] = metal::precise::rsqrt(acc / H + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device half* wr = w + r * H + lid * NR;
  device half* hr = hn + size_t(row) * H + lid * NR;
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * local_inv_mean[0];
    hr[i] = static_cast<half>(n * (1.0f + float(wr[i])));
  }

// ===== kPfMoeCombineRms
  // kPfMoeCombine followed by kRms of the next hyper-connection (the next layer's attn hyper or the final mixer) for
  // the NS streams of token s in one threadgroup: per column (thread lid: columns 4 lid .. 4 lid + 3) z as
  // kPfMoeCombine, hx[s, r H + c] += fp16(z * inj[s, r]) for the NS streams, then hn of every stream with kRms's
  // arithmetic and reduction order (see kPfInjectRms). Inputs as kPfMoeCombine + w half [NS H]; outputs hx (in place),
  // hn half [S, NS H]. Grid (512, S, 1), threadgroup (512, 1, 1).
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

// ===== kPfRowCopy
  // dst[i] = src[row * N + i] for row = prm[0] (the last row's lm_head input). Grid (N, 1, 1).
  uint i = thread_position_in_grid.x;
  dst[i] = srcm[size_t(prm[0]) * N + i];

// ===== kPfThinGemm
  // MLX gemm_thin_nax (steel/gemm/kernels/steel_gemm_thin_nax.h, 0.32.5) for y[M, N] = x[M, K] W^T with fp16 W [N, K]
  // (transpose_b, UM = UN = 2, SM = 1, no out source), the matmul MLX runs for N <= 64 or M <= 64 (in_proj_ba,
  // block_inject, and every fp16 projection of a chunk of <= 64 rows). SN = 1, KS = 4 for M < 2048, else SN = 2, KS = 2.
  // align_M / align_N / align_K as MLX's function constants. prm int [1] = M. Grid (ceil(M / 32) ceil(N / (32 SN))
  // * 32 SN KS, 1, 1), threadgroup (32 SN KS, 1, 1).
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device half, extents_t, metal::tensor_inline>;
  constexpr int UM = 2, UN = 2, SM = 1;
  constexpr int TSM = 16 * UM;
  constexpr int TSN = 16 * UN;
  constexpr int BK = 64;
  const int M = prm[0];
  constexpr int lda = K, ldb = K, ldd = N;
  const bool align_M = M % 32 == 0;
  constexpr bool align_N = N % (32 * SN) == 0;
  constexpr bool align_K = K % 64 == 0;
  const int tiles_m = (M + 31) / 32;
  const int k_iters = ((K + 63) / 64 + KS - 1) / KS;
  const device half* A = x;
  const device half* B = w;
  device half* D = y;
  const int tgp = threadgroup_position_in_grid.x;
  const int tile_m = tgp % tiles_m;
  const int tile_n = tgp / tiles_m;
  const int k_group = simdgroup_index_in_threadgroup / (SM * SN);
  const int sg = simdgroup_index_in_threadgroup % (SM * SN);
  int m_off = (tile_m * SM + sg % SM) * TSM;
  int n_off = (tile_n * SN + sg / SM) * TSN;
  const bool active = (align_M || m_off < M) && (align_N || n_off < N);
  if (!align_M && m_off + TSM > M && M >= TSM) m_off = M - TSM;
  if (!align_N && n_off + TSN > N && N >= TSN) n_off = N - TSN;
  const bool inside = (align_M || m_off + TSM <= M) && (align_N || n_off + TSN <= N);
  const int rows = active ? M - m_off : 0;
  const int cols = active ? N - n_off : 0;
  A += int64_t(m_off) * lda;
  B += int64_t(n_off) * ldb;
  D += int64_t(m_off) * ldd + n_off;
  tensor_t tA((device half*)A, extents_t(K, rows), strides_t{1, lda});
  tensor_t tB((device half*)B, extents_t(K, cols), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  auto b_tail = [&](int k) { return tB.template slice<metal::dynamic_extent, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, true, true,
                                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<half, half, float>();
  for (int it = 0; it < k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (!active || k >= K) continue;
    if (inside && (align_K || k + BK <= K)) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else if (inside) {
      auto a = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
      auto b = b_tail(k);
      op.run(a, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      tensor_t vA((device half*)A + k, extents_t(kk, rows), strides_t{1, lda});
      tensor_t vB((device half*)B + int64_t(k), extents_t(kk, cols), strides_t{1, ldb});
      op.run(vA, vB, Dacc);
    }
  }
  if constexpr (KS > 1) {
    using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    threadgroup float partials[(KS - 1) * SM * SN * kBlockSize];
    if (active && k_group > 0) {
      tg_tensor_t tP(partials + ((k_group - 1) * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active && k_group == 0) {
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(partials + (g * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        STEEL_PRAGMA_UNROLL
        for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
      }
    }
  }
  if (k_group != 0 || !active) return;
  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, half>();
  STEEL_PRAGMA_UNROLL
  for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = static_cast<half>(Dacc[i]);
  tensor_t tD(D, extents_t(cols, rows), strides_t{1, ldd});
  if (inside) {
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
  } else {
    Dout.store(tD);
  }

// ===== kPfRowsInt8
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
