// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// SSD-tiered KV (engine/longseq.rs, engine/tiered.rs): kernels of the paged decode path.
// ===== kPageMap
  // Logical token positions of the QSA selection -> rows of the RAM slot pool: phys[i] = ptab[tok[i] / P] * SR +
  // tok[i] % P for the n = prm[1] entries (the selection + tail of kIdxSel). Page-contiguous slots (SR = 4 P rows:
  // K head 0, K head 1, V head 0, V head 1): kAttnKeys (SPARSE) reads the pool unchanged with CAP = P, its K argument at
  // the pool and its V argument at pool + 2 P rows. ptab: the layer's page table (page -> slot, engine/longseq.rs); every
  // selected page is resident when this runs (the CPU hand-off after kIdxSel). Grid (ceil(n / 256) * 256, 1, 1),
  // threadgroup (256, 1, 1).
  uint i = thread_position_in_grid.x;
  if (int(i) >= prm[1]) return;
  int t = tok[i];
  int slot = ptab[t / P];
  phys[i] = slot < 0 ? 0 : slot * SR + t % P;  // never out of bounds (a caller bug: a non-resident page selected)
// ===== kIdxMask
  // The indexer scores raw (kIdxScores, as on the normal path) for kIdxSel when some pages are not resident: sc[g] =
  // raw[g], or -inf for a group of the ng = prm[3] complete ones whose page is not in RAM (ptab[4 g / P] < 0), so the
  // top-k is taken among resident groups. The CPU reads raw after the step to find the pages the exact selection
  // wanted (engine/tiered.rs). Grid (groups, 1, 1), threadgroup (256, 1, 1).
  const int g = thread_position_in_grid.x;
  if (g >= prm[3]) return;
  sc[g] = ptab[(g * 4) / P] >= 0 ? raw[g] : -INFINITY;
