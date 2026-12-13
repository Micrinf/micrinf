// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// SSD-tiered KV (engine/longseq.rs, engine/tiered.rs): kernels of the paged decode path.
// ===== kPageMap
  // Logical token positions of the QSA selection -> rows of the RAM slot pool: phys[i] = ptab[tok[i] / P] * SR +
  // tok[i] % P for the n = prm[1] entries (the selection + tail of kIdxTopk). Page-contiguous slots (SR = 4 P rows:
  // K head 0, K head 1, V head 0, V head 1): kSdpa (SPARSE) reads the pool unchanged with CAP = P, its K argument at
  // the pool and its V argument at pool + 2 P rows. ptab: the layer's page table (page -> slot, engine/longseq.rs); every
  // selected page is resident when this runs (the CPU hand-off after kIdxTopk). Grid (ceil(n / 256) * 256, 1, 1),
  // threadgroup (256, 1, 1).
  uint i = thread_position_in_grid.x;
  if (int(i) >= prm[1]) return;
  int t = tok[i];
  int slot = ptab[t / P];
  phys[i] = slot < 0 ? 0 : slot * SR + t % P;  // never out of bounds (a caller bug: a non-resident page selected)
// ===== kIdxScoreRes
  // kIdxScore restricted to resident pages (relaxed SSD tier, engine/split.rs `step_relaxed`): the same score of
  // the ng = prm[3] complete groups, written raw to scr (the CPU reads it after the step to find the pages the exact
  // selection wanted) and to sc for kIdxTopk with -inf for groups whose page is not resident (ptab[4 g / P] < 0), so
  // the top-k is taken among resident groups. Grid (32 * ceil(ng / 8) * 8, 1, 1), threadgroup (256, 1, 1).
  uint lane = thread_index_in_simdgroup;
  uint g = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
  const int ng = prm[3];
  if (int(g) >= ng) return;
  float tot = 0;
  for (int h = 0; h < IH; h++) {
    float d = 0;
    for (int j = 0; j < 4; j++) {
      uint c = lane * 4 + j;
      d += float(iq[h * ID + c]) * float(kg[size_t(g) * ID + c]);
    }
    d = simd_sum(d);
    float rl = metal::max(d, 0.0f);
    tot = rl + tot;
  }
  if (lane == 0) {
    float v = tot / isq[0];
    scr[g] = v;
    sc[g] = ptab[(g * 4) / P] >= 0 ? v : -INFINITY;
  }
