// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Portions of this file are ported from Apple MLX (mlx/backend/metal/kernels: rope.metal, arg_reduce (argpartition order)) and the Gated
// DeltaNet step (mx::fast::gated_delta_update semantics, utils.h log1p) through the engine kernels they are tree
// variants of (kernels/norm.metal kAttnPrep, kernels/attn.metal kIdx*, kernels/verify.metal kVDeltaStep)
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
// Tree verify pass (engine/tree.rs): the rows of a verify pass form a tree (row 0 the root, parent < row), each row a
// decode step of its token on its own path. These kernels are the decode / verify kernels with the path-dependent
// addresses taken from the row's parameters (int row prm, 64 ints, engine/tree.rs `TP_*`); every value they compute
// is computed with the same operations in the same order as the kernel they are a variant of, so each row's results
// are bit-identical to plain decoding along its path.
//   prm[0] logical position pos0 + depth   prm[1] keys attended (n_attn)   prm[2] group completed by the row or -1
//   prm[3] complete groups ng               prm[4] T = prm[0] + 1             prm[5] K/V write row pos0 + r
//   prm[6] indexer key ring row pos0 + r    prm[7] row r                      prm[8] pos0
//   prm[9] gc = pos0 / 4 (first group not complete before the tree)          prm[10] parent (-1: root)
//   prm[11] depth                           prm[12..15) conv window (row of qkvz >= 0, or -1 - committed conv row)
//   prm[16..20) tree group slot (row) of group gc + j on the row's path (-1: not complete)
//   prm[20..24) indexer key ring rows of the 4 members of the group the row completes
//   prm[24..40) the row's path: row of its ancestor at depth d (prm[24 + depth] = r)
// ===== kTAttnPrep
  // kAttnPrep (kernels/norm.metal) of a tree row: RoPE / query at the logical position prm[0], the K / V row written
  // at cache row prm[5] (logical slot pos0 + r, through the page table) and the raw indexer key at ring row prm[6].
  // Everything else is kAttnPrep's code. Grid ((NH + NKV) * 64, 1, 1), threadgroup (64, 1, 1).
  constexpr int NR = 4;
  constexpr int TG = HD / NR;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[32];
  threadgroup half normed[HD];
  threadgroup half k8[KQ == 0 ? 1 : HD];
  uint lid = thread_position_in_threadgroup.x, hh = threadgroup_position_in_grid.x;
  uint simd_lane_id = thread_index_in_simdgroup, simd_group_id = simdgroup_index_in_threadgroup;
  const int pos = prm[0];
  const int wrow = prm[5];
  const int prow = kv_row<LP>(pt, wrow);
  bool isq = hh < NH;
  uint j = isq ? 0 : hh - NH;
  const device half* xr = isq ? qg + hh * 2 * HD : kv + j * HD;
  const device half* wr = isq ? qn : kn;
  float acc = 0;
  float thread_x[NR];
  for (int i = 0; i < NR; i++) {
    thread_x[i] = xr[lid * NR + i];
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) local_inv_mean[0] = metal::precise::rsqrt(acc / HD + 1e-6f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * local_inv_mean[0];
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(wr[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* dst = isq ? q + hh * HD : kc + (size_t(j) * CAP + prow) * HD;
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < HD; d += TG) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float fd = static_cast<float>(dd) / static_cast<float>(HALF);
      float inv_freq = metal::precise::exp2(-fd * rb[0]);
      float L = 1.0f * static_cast<float>(pos);
      float theta = L * inv_freq;
      float costheta = metal::fast::cos(theta);
      float sintheta = metal::fast::sin(theta);
      float x1 = static_cast<float>(normed[dd]);
      float x2 = static_cast<float>(normed[dd + HALF]);
      float r = d < HALF ? x1 * costheta - x2 * sintheta : x1 * sintheta + x2 * costheta;
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    if (KQ != 0 && !isq) k8[d] = o;
    else dst[d] = o;
  }
  if (!isq) {
    if constexpr (KQ == 0) {
      device half* vd = vc + (size_t(j) * CAP + prow) * HD;
      for (uint d = lid; d < HD; d += TG) vd[d] = kv[NKV * HD + j * HD + d];
    } else {
      static_assert(TG * 4 == HD, "4 values per thread");
      constexpr int ROW = q4_kv_row<HD, KQ>();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const size_t r = (size_t(j) * CAP + prow) * ROW;
      q4_kv8_put4<HD, KQ>((device char*)kc + r, lid, half4(k8[4 * lid], k8[4 * lid + 1], k8[4 * lid + 2], k8[4 * lid + 3]));
      q4_kv8_put4<HD, KQ>((device char*)vc + r, lid, *(const device half4*)(kv + NKV * HD + j * HD + 4 * lid));
    }
    if (j == 0) {
      for (uint d = lid; d < ID; d += TG) ik[(size_t(prm[6]) & 8191) * ID + d] = qk[IH * ID + d];  // ring (kv::IK_RING)
    }
  }
// ===== kTIdxGroupKey
  // kIdxGroupKey (kernels/attn.metal) of a tree row: the group g = prm[2] that the row completes (g < 0: none), its 4
  // members read at ring rows prm[20..24) (committed positions, or the slots of the row's ancestors), the key written
  // to the row's tree slot kgt[prm[7]] (the commit copies the accepted path's into kg). Grid (32, 1, 1), tg (32, 1, 1).
  constexpr int NR = 4;
  threadgroup half normed[ID];
  uint lid = thread_position_in_threadgroup.x;
  const int g = prm[2];
  if (g < 0) return;
  float thread_x[NR];
  float acc = 0;
  for (int i = 0; i < NR; i++) {
    uint d = lid * NR + i;
    float t = 0;
    for (int r = 0; r < 4; r++) t = float(ik[(size_t(prm[20 + r]) & 8191) * ID + d]) + t;  // ring (kv::IK_RING)
    float m = t * 0.25f;
    thread_x[i] = float(half(m));
    acc += thread_x[i] * thread_x[i];
  }
  acc = simd_sum(acc);
  float inv = metal::precise::rsqrt(acc / ID + 1e-6f);
  for (int i = 0; i < NR; i++) {
    float n = thread_x[i] * inv;
    normed[lid * NR + i] = static_cast<half>(n * (1.0f + float(kw[lid * NR + i])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int HALF = RD / 2;
  for (uint d = lid; d < ID; d += 32) {
    half o;
    if (d < RD) {
      uint dd = d < HALF ? d : d - HALF;
      float e = float(2 * dd) / float(RD);
      float pw = metal::precise::pow(th[0], e);
      float invf = 1.0f / pw;
      float f = float(g * 4) * invf;
      float cs = metal::precise::cos(f), sn = metal::precise::sin(f);
      float x1 = float(normed[dd]), x2 = float(normed[dd + HALF]);
      float r;
      if (d < HALF) {
        float p1 = x1 * cs;
        float p2 = x2 * sn;
        r = p1 - p2;
      } else {
        float p1 = x2 * cs;
        float p2 = x1 * sn;
        r = p1 + p2;
      }
      o = static_cast<half>(r);
    } else {
      o = normed[d];
    }
    kgt[size_t(prm[7]) * ID + d] = o;
  }
// ===== kTIdxScore
  // kIdxScore (kernels/attn.metal) of a tree row: groups g < gc = prm[9] from kg (committed), the groups completed on
  // the row's path from the tree slots kgt[prm[16 + g - gc]]. Dense rows (ng <= KG: no selection) return at once.
  // Grid (32 * ceil(ng / 8) * 8, 1, 1), threadgroup (256, 1, 1).
  uint lane = thread_index_in_simdgroup;
  uint g = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
  const int ng = prm[3];
  if (ng <= KG || int(g) >= ng) return;
  const int gc = prm[9];
  float tot = 0;
  const device half* kgr = int(g) < gc ? kg + size_t(kv_grp<LP>(pt, int(g))) * ID : kgt + size_t(prm[16 + int(g) - gc]) * ID;
  for (int h = 0; h < IH; h++) {
    float d = 0;
    for (int j = 0; j < 4; j++) {
      uint c = lane * 4 + j;
      d += float(iq[h * ID + c]) * float(kgr[c]);
    }
    d = simd_sum(d);
    float rl = metal::max(d, 0.0f);
    tot = rl + tot;
  }
  if (lane == 0) sc[g] = tot / isq[0];
// ===== kTIdxTopk
  // The attended keys of a tree row as physical cache rows (for the SPARSE kSdpa, which reads key i at row toks[i]
  // with the dense path's loop and arithmetic): logical position q < pos0 = prm[8] -> its own row, q >= pos0 -> the
  // slot pos0 + prm[24 + q - pos0] of the row's ancestor at that depth. Dense rows (ng = prm[3] <= KG): every key
  // 0 .. T - 1 (T = prm[4]). Sparse rows: kIdxTopk's selection (kernels/attn.metal, same code: the scores are plain
  // decoding's), the selected groups and the tail ng * 4 .. T - 1 mapped the same way.
  // Grid (1024, 1, 1), threadgroup (1024, 1, 1). KG <= 1024, a power of two.
  threadgroup atomic_uint hist[256];
  threadgroup atomic_uint sh_cnt[1];
  threadgroup uint sh_prefix[1], sh_need[1];
  threadgroup uint chunk_eq[1024];
  threadgroup ulong sel[KG];
  uint tid = thread_position_in_threadgroup.x;
  const int ng = prm[3];
  const int T = prm[4];
  const int pos0 = prm[8];
  const int gc = prm[9];
  auto trow = [&](int q) -> int { return q < pos0 ? kv_row<LP>(pt, q) : kv_row<LP>(pt, pos0 + prm[24 + q - pos0]); };
  if (ng <= KG) {
    for (int q = tid; q < T; q += 1024) toks[q] = trow(q);
    return;
  }
  auto keyf = [&](int i) -> uint {
    uint b = as_type<uint>(sc[i]);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  };
  uint prefix = 0, pmask = 0;
  uint need = KG;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < ng; i += 1024) {
      uint k = keyf(i);
      if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFF], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint acc = 0;
      int bsel = 0;
      for (int bkt = 255; bkt >= 0; bkt--) {
        uint hb = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
        if (acc + hb >= need) { bsel = bkt; break; }
        acc += hb;
      }
      sh_prefix[0] = prefix | (uint(bsel) << shift);
      sh_need[0] = need - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_prefix[0];
    need = sh_need[0];
    pmask |= 0xFFu << shift;
  }
  const int per = (ng + 1023) / 1024;
  int i0 = tid * per, i1 = min(ng, i0 + per);
  uint neq = 0;
  for (int i = i0; i < i1; i++) neq += keyf(i) == prefix ? 1u : 0u;
  chunk_eq[tid] = neq;
  if (tid == 0) atomic_store_explicit(&sh_cnt[0], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0;
  for (uint t = 0; t < tid; t++) before += chunk_eq[t];
  for (int i = i0; i < i1; i++) {
    uint k = keyf(i);
    bool take = k > prefix;
    if (k == prefix) { take = before < need; before++; }
    if (take) {
      uint slot = atomic_fetch_add_explicit(&sh_cnt[0], 1u, memory_order_relaxed);
      sel[slot] = (ulong(k) << 32) | ulong(0xFFFFFFFFu - uint(i));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= KG; k <<= 1) {
    for (uint j = k >> 1; j > 0; j >>= 1) {
      if (tid < KG / 2) {
        uint i = 2 * j * (tid / j) + (tid % j);
        uint p = i + j;
        ulong a = sel[i], c = sel[p];
        bool desc = (i & k) == 0;
        if (desc ? (a < c) : (a > c)) { sel[i] = c; sel[p] = a; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < KG) {
    uint gi = 0xFFFFFFFFu - uint(sel[tid] & 0xFFFFFFFFul);
    if (int(gi) < gc) {
      const int pg = kv_grp<LP>(pt, int(gi));
      for (int r = 0; r < 4; r++) toks[tid * 4 + r] = pg * 4 + r;
    } else {
      for (int r = 0; r < 4; r++) toks[tid * 4 + r] = trow(int(gi) * 4 + r);
    }
  }
  if (tid < uint(T - ng * 4)) toks[KG * 4 + tid] = trow(ng * 4 + tid);
// ===== kTPleConv
  // kPleConv (kernels/misc.metal) of a tree row: the input state is the parent's output state (scr slot prm[10]) or,
  // for the root, the committed one; the output state goes to the row's own slot. Grid (HC, 1, 1).
  uint c = thread_position_in_grid.x;
  const int par = prm[10];
  const device half* st = par < 0 ? root : scr + size_t(par) * 9 * HC;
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
// ===== kTDeltaStep
  // kVDeltaStep (kernels/verify.metal) over the NT rows of a tree, in row order: row t takes qkvz[t ...], ba[t ...],
  // the conv window of its path (prm[12..15) of row t: a qkvz row, or -1 - w for committed conv row w of cst) and
  // the recurrent state after its parent. Per (row, head) the normalized k, v and beta, g ("tape") stay in
  // threadgroup memory and go to tape[t][h] (device, for the commit's kTDeltaFold); no per-row state is written.
  // A row whose parent is the previous row continues the state in registers; otherwise every thread reloads its
  // elements of the committed state st and folds the tape rows of the row's ancestors (root .. parent) with exactly
  // the update arithmetic they had, so every row's state and output are bit-identical to decode steps along its
  // path. Row t writes its conv state to slot t of ncsts. tp: the rows' int parameters (64 ints per row).
  // Trees of more than 16 rows keep the current row's tape in threadgroup slot t % 16 and fold the ancestors' from the
  // device copy (the same values). Grid (NV * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr uint KD = NK * DK, CD = 2 * KD + NV * DV, REP = NV / NK;
  constexpr uint QS = CD + NV * DV;
  constexpr uint TW = DK + DV + 2;
  uint h = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  uint hk = h / REP;
  constexpr uint TT = NT < 16 ? NT : 16;   // threadgroup tape slots
  threadgroup float qs[DK], tk[TT][DK], tv[TT][DV], os[DV];
  threadgroup float tb[TT][2];
  threadgroup float scal[4];
  float4 sreg[4];
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    sreg[i] = *((const device float4*)(st + o));
  }
  int held = -1;  // row whose state the registers hold (-1: the committed state)
  for (uint t = 0; t < NT; ++t) {
    const device int* p = tp + t * 64;
    const device half* qz = qkvz + size_t(t) * QS;
    if (tid < 2 * DK + DV) {
      uint part = tid < DK ? 0 : (tid < 2 * DK ? 1 : 2);
      uint j = part == 0 ? tid : (part == 1 ? tid - DK : tid - 2 * DK);
      uint c = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + j);
      half win[3];
      for (uint q = 0; q < 3; ++q) {
        int w = p[12 + q];
        win[q] = w < 0 ? cst[uint(-1 - w) * CD + c] : qkvz[size_t(w) * QS + c];
      }
      half s0 = win[0], s1 = win[1], s2 = win[2], xn = qz[c];
      float acc = float(cw[c * 4 + 0]) * float(s0) + float(cw[c * 4 + 1]) * float(s1) + float(cw[c * 4 + 2]) * float(s2) +
                  float(cw[c * 4 + 3]) * float(xn);
      half co = half(acc);
      half sgm = half(1.0f / (1.0f + metal::exp(-float(co))));
      half y = co * sgm;
      if (part == 2 || h % REP == 0) {
        device half* nc = ncsts + size_t(t) * 3 * CD;
        nc[c] = s1; nc[CD + c] = s2; nc[2 * CD + c] = xn;
      }
      if (part == 0) qs[j] = float(y); else if (part == 1) tk[t % TT][j] = float(y); else tv[t % TT][j] = float(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
      threadgroup float* tt = sg == 0 ? qs : tk[t % TT];
      float v0 = tt[lane * 4], v1 = tt[lane * 4 + 1], v2 = tt[lane * 4 + 2], v3 = tt[lane * 4 + 3];
      float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      float rr = metal::precise::rsqrt(ss / float(DK) + prm[1]);
      half scl = half(sg == 0 ? prm[2] * prm[2] : prm[2]);
      tt[lane * 4] = float(half(v0 * rr) * scl);
      tt[lane * 4 + 1] = float(half(v1 * rr) * scl);
      tt[lane * 4 + 2] = float(half(v2 * rr) * scl);
      tt[lane * 4 + 3] = float(half(v3 * rr) * scl);
    } else if (sg == 2 && lane == 0) {
      const device half* bt = ba + size_t(t) * 2 * NV;
      float b = float(bt[h]), a = float(bt[NV + h]);
      tb[t % TT][0] = float(half(1.0f / (1.0f + metal::exp(-b))));
      float xa = a + float(dtb[h]);
      float sp = metal::max(xa, 0.0f) + log1p(metal::exp(-metal::abs(xa)));
      tb[t % TT][1] = metal::exp(-metal::exp(float(alog[h])) * sp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      device float* tw = tape + (size_t(t) * NV + h) * TW;
      if (tid < DK) tw[tid] = tk[t % TT][tid];
      else if (tid < DK + DV) tw[tid] = tv[t % TT][tid - DK];
      else if (tid < DK + DV + 2) tw[tid] = tb[t % TT][tid - DK - DV];
    }
    const int par = p[10];
    if (par != held) {
      // the state after the parent: the committed state, then the tape rows of root .. parent
      const int depth = p[11];
      for (uint i = 0; i < 4; ++i) {
        uint r = sg * 4 + i;
        size_t o = (size_t(h) * DV + r) * DK + lane * 4;
        sreg[i] = *((const device float4*)(st + o));
      }
      for (int d = 0; d < depth; ++d) {
        const int a = p[24 + d];
        const device float* ta = tape + (size_t(a) * NV + h) * TW;   // trees of more than TT rows
        float beta = NT <= TT ? tb[a][0] : ta[DK + DV], g = NT <= TT ? tb[a][1] : ta[DK + DV + 1];
        // (scalar loads from the device tape: a row of TW = DK + DV + 2 floats is only 8-byte aligned)
        float4 kk = NT <= TT ? float4(tk[a][lane * 4], tk[a][lane * 4 + 1], tk[a][lane * 4 + 2], tk[a][lane * 4 + 3])
                             : float4(ta[lane * 4], ta[lane * 4 + 1], ta[lane * 4 + 2], ta[lane * 4 + 3]);
        for (uint i = 0; i < 4; ++i) {
          uint r = sg * 4 + i;
          float4 s = sreg[i];
          s *= g;
          float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
          float delta = ((NT <= TT ? tv[a][r] : ta[DK + r]) - kv) * beta;
          s += kk * delta;
          sreg[i] = s;
        }
      }
    }
    const uint ts = t % TT;
    float beta = tb[ts][0], g = tb[ts][1];
    float4 kk = float4(tk[ts][lane * 4], tk[ts][lane * 4 + 1], tk[ts][lane * 4 + 2], tk[ts][lane * 4 + 3]);
    float4 qq = float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    for (uint i = 0; i < 4; ++i) {
      uint r = sg * 4 + i;
      float4 s = sreg[i];
      s *= g;
      float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
      float delta = (tv[ts][r] - kv) * beta;
      s += kk * delta;
      float out = simd_sum(s.x * qq.x + s.y * qq.y + s.z * qq.z + s.w * qq.w);
      sreg[i] = s;
      if (lane == 0) os[r] = float(half(out));
    }
    held = int(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float ss = 0.0f;
      for (uint i = 0; i < DV / 32; ++i) { float v = os[lane * (DV / 32) + i]; ss += v * v; }
      ss = simd_sum(ss);
      if (lane == 0) scal[2] = metal::precise::rsqrt(ss / float(DV) + prm[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < DV) {
      half hn = half(os[tid] * scal[2]);
      hn = nw[tid] * hn;
      float z = float(qz[CD + h * DV + tid]);
      hout[size_t(t) * NV * DV + h * DV + tid] = half(float(hn) * (1.0f / (1.0f + metal::exp(-z))));
    }
    // the next row rewrites qs / os / scal (and, past TT rows, reads this row's device tape)
    threadgroup_barrier(NT <= TT ? mem_flags::mem_threadgroup : mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
// ===== kTDeltaFold
  // Commit of a tree verify pass: the state after the accepted path = the committed state st with the tape rows
  // pr[1 .. 1 + pr[0]) (root first) folded in, with kTDeltaStep's update arithmetic and thread layout (bit-identical
  // to the decode steps of the path). st is read and written in place (each element by the same thread).
  // Grid (NV * 1024, 1, 1), threadgroup (1024, 1, 1).
  constexpr uint TW = DK + DV + 2;
  uint h = threadgroup_position_in_grid.x;
  uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const int n = pr[0];
  float4 sreg[4];
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    sreg[i] = *((const device float4*)(st + o));
  }
  for (int j = 0; j < n; ++j) {
    const device float* tw = tape + (size_t(pr[1 + j]) * NV + h) * TW;
    float beta = tw[DK + DV], g = tw[DK + DV + 1];
    float4 kk = float4(tw[lane * 4], tw[lane * 4 + 1], tw[lane * 4 + 2], tw[lane * 4 + 3]);
    for (uint i = 0; i < 4; ++i) {
      uint r = sg * 4 + i;
      float4 s = sreg[i];
      s *= g;
      float kv = simd_sum(s.x * kk.x + s.y * kk.y + s.z * kk.z + s.w * kk.w);
      float delta = (tw[DK + r] - kv) * beta;
      s += kk * delta;
      sreg[i] = s;
    }
  }
  for (uint i = 0; i < 4; ++i) {
    uint r = sg * 4 + i;
    size_t o = (size_t(h) * DV + r) * DK + lane * 4;
    *((device float4*)(st + o)) = sreg[i];
  }
