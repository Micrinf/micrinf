// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Routed experts (trellis codes decoded on the fly): decode, 2- to 16-row verify, grouped verify passes, column tiles,
// router top-k, shared-expert dot, combine and SwiGLU.
//
// Trellis expert kernels. Expert weights are stored as bitshift-trellis codes decoded on the fly. How a part (gate_up or
// down) of a record is coded - its codec: stream bits per segment, words per segment, codebook - comes from the format
// table in src/store.rs (codecs: src/codec.rs), whose generated header (store::metal_header: TRELLIS_SWITCH, the
// per-expert map entry TrellisExpert, the bank addressing, then trellis_codec_lib below) precedes these kernels.
// Each kernel locates an expert through the per-expert map `emap` of its projection's bank (gate_up: gv, gs; down: dv,
// ds; shared by all formats) and runs its decode for the expert's part codec through TRELLIS_SWITCH.
// experts_grouped_prefill_nax multiplies with the MLX NAX tiles of nax.metal (MIT, Apple).
//
//   experts_up, experts_down  fused routed experts of one decode token (gate/up + swiglu, then down)
//   experts_up_verify, experts_down_verify  the same for a 2-row verify pass, one weight decode per distinct expert
//   experts_up_grouped_verify, experts_down_input_verify, experts_down_grouped_verify  verify passes of up to 16 rows
//     grouped by expert (one decode per chunk of rows)
//   experts_tiles_verify, kXGather, experts_up_tiles_verify / B  grouped verify passes: picks grouped into expert
//     tiles, column tiles
//                 (few rows: experts_up_grouped_verify's decode); experts of more rows on kXCanA / B
//   experts_router_topk   decode router: softmax over the expert logits, top-k, renormalised
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: hadamard.h (experts_hadamard_sin), rope.metal, gemv.h (GEMVKernel) and the dot product order (experts_shared_gate_dot), reduction orders (experts_combine, experts_swiglu_fp16), quantized.h (affine_dequantize, affine_quantize))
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
// ===== experts_up

  constexpr uint I = M_INTER;
  uint k = threadgroup_position_in_grid.y;
  int e = idx[k];
  const uint XO = (k / XDIV) * M_H;   // input row of this pair (decode: XDIV = K -> row 0)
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
// ===== experts_down

  constexpr uint I = M_INTER, H = M_H;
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
// ===== experts_up_verify
  // Verify pass of 2 rows, routed experts gate/up + swiglu for the 16 (row, expert) pairs p = row * 8 + k: the
  // threadgroups of the first pair of each distinct expert decode its weights once for both rows when both rows picked
  // it (seg_dot2; the other row's pair threadgroups exit), else for the one row. Per row bit-identical with experts_up
  // (trellis experts; other experts give h = 0 as in experts_up). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 16, 1), threadgroup (256, 1, 1).
  constexpr uint I = M_INTER;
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
  const device uint4* xv0 = (const device uint4*)(xh + (p / 8) * M_H);
  const device uint4* xv1 = (const device uint4*)(xh + M_H);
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
// ===== experts_down_verify
  // Verify pass of 2 rows, routed experts down for the 16 pairs, one weight decode per distinct expert for both rows
  // when both picked it (see experts_up_verify). Per row bit-identical with experts_down (trellis experts; others give
  // y = 0). Grid ((2048 * 4 / (256 * RB)) * 256, 16, 1), threadgroup (256, 1, 1).
  constexpr uint I = M_INTER, H = M_H;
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
// ===== experts_up_grouped_verify
  // Verify pass of R rows (R <= 16), routed experts gate/up + swiglu for the 8 R (row, expert) pairs p = row * 8 + k,
  // grouped by expert: the pairs that picked an expert (in pair order) are taken 8 at a time by the threadgroups of
  // each chunk's first pair, which decode the weights once for the chunk's rows (vexp_a_rows, rows read from device
  // memory; the other pairs' threadgroups exit). Per row bit-identical with experts_up (trellis experts; other experts
  // give h = 0 as in experts_up). Input row r = xh[r * 2048 ...].
  // Grid ((512 / (8 RP)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  const uint p = threadgroup_position_in_grid.y;
  uint pm[8] = {p, p, p, p, p, p, p, p};
  const uint nm = vexp_chunk(idx, 8 * uint(R), p, thread_index_in_simdgroup, pm);
  if (nm == 0) return;
  const uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + simdgroup_index_in_threadgroup * RP;
  vexp_a_rows<RP>(pm, nm, trellis_expert(emap, idx[p]), xh, gv, gs, h, rp0, thread_index_in_simdgroup);
// ===== experts_down_input_verify
  // Verify pass: the routed experts' down-projection input of pair p = 8 y + simdgroup (signs + Hadamard by had512_sg,
  // exactly experts_down's staging) as fp16 to device memory, hs[p * 512 ...]. Grid (256, pairs / 8, 1), threadgroup
  // (256, 1, 1).
  constexpr uint I = M_INTER, SEG = 65;
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const uint p = threadgroup_position_in_grid.y * 8 + sg;
  threadgroup half2 hv[8][4 * SEG];
  had512_sg(h + p * I, sdn, hv[sg], lane);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device half2* o = (device half2*)(hs + p * I);
  for (uint i = lane; i < I / 2; i += 32) o[i] = hv[sg][(i / 64) * SEG + i % 64];
// ===== experts_down_grouped_verify
  // Verify pass of R rows (R <= 16), routed experts down for the 8 R pairs from experts_down_input_verify's inputs hs,
  // grouped by expert as experts_up_grouped_verify (one decode per chunk of at most 8 rows that picked the expert, rows
  // read from device memory). Per row bit-identical with experts_down (trellis experts; others give y = 0).
  // Grid ((2048 * 4 / (256 * RB)) * 256, 8 R, 1), threadgroup (256, 1, 1).
  const uint p = threadgroup_position_in_grid.y;
  uint pm[8] = {p, p, p, p, p, p, p, p};
  const uint nm = vexp_chunk(idx, 8 * uint(R), p, thread_index_in_simdgroup, pm);
  if (nm == 0) return;
  vexp_b_rows<RB>(pm, nm, trellis_expert(emap, idx[p]), hs, dv, ds, y, threadgroup_position_in_grid.x * RB * 256,
                  thread_position_in_threadgroup.x, thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
// ===== experts_tiles_verify
  // Expert tiles of a grouped verify pass of R rows (one threadgroup; thread e = expert e): the 8 R (row, expert)
  // picks p = row * 8 + k grouped by expert into gp (expert by expert, each expert's picks in pair order); an expert
  // with n >= SMIN picks gets staged tiles st[i] = (expert, rows, first pick, 0) of at most CAP rows (kXCanA /
  // kXCanB: one decode of the expert per tile), one with 1 <= n < SMIN column tiles ct[i] of at most 8 rows
  // (experts_up_tiles_verify / experts_down_tiles_verify: per row bit-identical with experts_up / experts_down; SMIN
  // past R: an exact pass); cnt = (staged tiles, column tiles). Grid (256, 1, 1), threadgroup (256, 1, 1).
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
// ===== experts_up_tiles_verify
  // Column tiles of a grouped verify pass (experts_tiles_verify: experts with fewer than SMIN rows): gate/up + swiglu
  // of tile t = threadgroup y as experts_up_grouped_verify (vexp_a_rows: per row bit-identical with experts_up). Grid
  // ((512 / (8 RP)) * 256, 8 R, 1), threadgroup (256, 1, 1); tiles past cnt[1] exit.
  const uint t = threadgroup_position_in_grid.y;
  if (t >= cnt[1]) return;
  const uint4 tile = ((const device uint4*)ctiles)[t];
  uint pm[8];
  for (uint m = 0; m < 8; ++m) pm[m] = gp[tile.z + min(m, tile.y - 1)];
  const uint rp0 = threadgroup_position_in_grid.x * (8 * RP) + simdgroup_index_in_threadgroup * RP;
  vexp_a_rows<RP>(pm, tile.y, trellis_expert(emap, int(tile.x)), xh, gv, gs, h, rp0, thread_index_in_simdgroup);
// ===== experts_down_tiles_verify
  // Column tiles of a grouped verify pass: the down projection of tile t = threadgroup y as experts_down_grouped_verify
  // (vexp_b_rows). Grid ((2048 * 4 / (256 * RB)) * 256, 8 R, 1), threadgroup (256, 1, 1); tiles past cnt[1] exit.
  const uint t = threadgroup_position_in_grid.y;
  if (t >= cnt[1]) return;
  const uint4 tile = ((const device uint4*)ctiles)[t];
  uint pm[8];
  for (uint m = 0; m < 8; ++m) pm[m] = gp[tile.z + min(m, tile.y - 1)];
  vexp_b_rows<RB>(pm, tile.y, trellis_expert(emap, int(tile.x)), hs, dv, ds, y, threadgroup_position_in_grid.x * RB * 256,
                  thread_position_in_threadgroup.x, thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
// ===== experts_router_topk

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
// ===== experts_hadamard_sin
  // xh = hadamard_transform(x * sin, scale 1) for N = 2048 fp16 values: the fp16 product (MLX multiply) then MLX
  // hadamard_n<half, 2048, 16, 4> (hadamard.h: two radix-16 stages and a final radix-8 stage in threadgroup fp16
  // memory, float butterflies, fp16 rounding after each stage). Grid (128, 1, 1), threadgroup (128, 1, 1). RZ: grid
  // (128, R, 1), threadgroup y = row (x / output rows of 2048).
  if (RZ) {
    x += size_t(threadgroup_position_in_grid.y) * M_H;
    xh += size_t(threadgroup_position_in_grid.y) * M_H;
  }
  constexpr short N = M_H, max_radix = 16, read_width = 4;
  constexpr short num_threads = N / max_radix;
  constexpr short logN = 11, logR = 4;
  constexpr short num_steps = logN / logR;
  constexpr short logFinal = logN % logR;
  constexpr short final_radix = 1 << logFinal;
  short i = thread_position_in_grid.x;
  threadgroup half buf[N];
  for (short j = 0; j < max_radix / read_width; j++) {
    short index = j * read_width * num_threads + i * read_width;
    for (short r = 0; r < read_width; r++) buf[index + r] = x[index + r] * sgn[index + r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  for (int t = 0; t < max_radix / final_radix; t++) {
    short index = i + t * num_threads;
    short k = index & (h - 1);
    short j = ((index - k) << logFinal) + k;
    for (short r = 0; r < final_radix; r++) xr[r] = buf[j + h * r];
    q4_radix<final_radix>(xr);
    for (short r = 0; r < final_radix; r++) buf[j + h * r] = half(xr[r]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short j = 0; j < max_radix / read_width; j++) {
    short index = j * read_width * num_threads + i * read_width;
    for (short r = 0; r < read_width; r++) xh[index + r] = half(buf[index + r] * 1.0f);
  }
// ===== experts_shared_gate_dot
  // y[0] = fp16(dot(a, b)) for K <= 16384 fp16 values: MLX dot_product (dot.h, 32 items per thread, 512 threads) whose
  // single partial is then copied (MLX all-reduce of one element + cast), as mx::matmul does for a [1, K] x [K, 1]
  // product. OUT_SIG: write sigmoid of the fp16 result instead (MLX Sigmoid in fp16). Grid (512, 1, 1), threadgroup
  // (512, 1, 1). YS > 0: grid (512, R, 1), threadgroup y = input row (a rows of K, y[row YS]).
  if (YS > 0) {
    a += size_t(threadgroup_position_in_grid.y) * K;
    y += size_t(threadgroup_position_in_grid.y) * YS;
  }
  constexpr int ITEMS = 32, VEC = 8, SG = 16;
  uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, simd_id = simdgroup_index_in_threadgroup;
  int start = (simd_id * 32) * ITEMS + lane * VEC;
  float4 c = 0.0f;
  for (int i = 0; i < ITEMS; i += VEC) {
    int id = start + i * ITEMS;
    if (id + VEC <= K) {
      for (int j = 0; j < VEC; j += 4) {
        c += float4(*reinterpret_cast<const device half4*>(a + id + j)) * float4(*reinterpret_cast<const device half4*>(b + id + j));
      }
    } else {
      for (int j = 0; j < VEC; ++j) {
        int nidx = id + j;
        if (nidx < K) c[j & 3] += float(a[nidx]) * float(b[nidx]);
      }
    }
  }
  threadgroup float smem[SG];
  float sum = c[0] + c[1] + c[2] + c[3];
  sum = simd_sum(sum);
  if (lane == 0) smem[simd_id] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < SG) {
    sum = smem[tid];
    sum = simd_sum(sum);
    if (tid == 0) y[0] = OUT_SIG ? q4_sigmoid(static_cast<half>(sum)) : static_cast<half>(sum);
  }
// ===== experts_combine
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
// ===== experts_swiglu_fp16
  // a[i] = silu(gu[i]) * gu[I + i] (fp16 ops), for the FP16 routed expert prm[0]; skipped unless it is among idx.
  // Grid (I, 1, 1).
  bool hit = false;
  for (int k = 0; k < 8; k++) hit = hit || (idx[k] == prm[0]);
  if (!hit) return;
  uint i = thread_position_in_grid.x;
  a[i] = q4_silu(gu[i]) * gu[I + i];
