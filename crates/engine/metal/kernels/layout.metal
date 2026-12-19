// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The page layout model (PP-DocLayoutV4: HGNetV2 backbone, hybrid encoder, 6-layer decoder with deformable attention)
// besides its fp16 products (dense_matmul_prefill_nax; K and N multiples of 64 and 128, rows rounded up to 64).
//
// Activations are fp16, rows = pixels (NHWC), `ld` = the row stride in values and `off` = the first column, so a layer
// can write into the middle of a wider buffer (feature concatenation costs nothing). A convolution is `layout_conv_im2col`
// (patches as rows, columns in the order (ky, kx, channel), zero padded to Kpad) + the product + `layout_conv_bias_act`
// (bias, activation, optional residual); batch norm is folded into the weights on the host. `prm` holds sizes as int32.
//
// Activation codes (ACT): 0 none, 1 relu, 2 silu, 3 gelu (erf).

// ===== layout_image_interleave
  // The page's planar float [3][P] as half rows of 4 values (the 4th is zero): out[p][c]. prm = [P]; grid (P, 1, 1)
  const int p = int(thread_position_in_grid.x);
  if (p < prm[0]) {
    for (int c = 0; c < 3; c++) out[p * 4 + c] = half(img[c * size_t(prm[0]) + p]);
    out[p * 4 + 3] = half(0.0f);
  }

// ===== layout_conv_im2col
  // col[r][kk], kk = (ky * k + kx) * C + c: the input value of output pixel r at tap (ky, kx) (zero outside the image),
  // zeros for kk >= k k C up to Kpad. The input is [H * W][ld] with C channels from column off. A thread makes V values
  // (V 8: 16 bytes at a time, needs C, ld, off and Kpad multiples of 8).
  // prm = [H, W, C, ld, off, k, stride, pad, dilation, Wo, Kpad, rows]; grid (Kpad / V, rows, 1)
  const int kk = int(thread_position_in_grid.x) * V, r = int(thread_position_in_grid.y);
  const int H = prm[0], W = prm[1], C = prm[2], k = prm[5];
  device half* o = col + size_t(r) * prm[10] + kk;
  if (kk < k * k * C) {
    const int c = kk % C, t = kk / C, kx = t % k, ky = t / k;
    const int oy = r / prm[9], ox = r % prm[9];
    const int y = oy * prm[6] - prm[7] + ky * prm[8], x = ox * prm[6] - prm[7] + kx * prm[8];
    if (V == 8) {
      float4 v = float4(0.0f);
      if (y >= 0 && y < H && x >= 0 && x < W) v = *(const device float4*)(src + size_t(y * W + x) * prm[3] + prm[4] + c);
      *(device float4*)o = v;
    } else {
      o[0] = (y >= 0 && y < H && x >= 0 && x < W) ? src[size_t(y * W + x) * prm[3] + prm[4] + c] : half(0.0f);
    }
  } else {
    for (int i = 0; i < V; i++) o[i] = half(0.0f);
  }

// ===== layout_conv_bias_act
  // dst[r][offd + c] = act(y[r][c] + bias[c]) (+ res[r][offr + c] when RES), c < N, r < rows, all fp16 with float sums.
  // prm = [rows, N, ldy, ldd, offd, ldr, offr]; grid (N, rows, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  float v = float(y[size_t(r) * prm[2] + c]) + float(bias[c]);
  if (ACT == 1) v = metal::max(v, 0.0f);
  if (ACT == 2) v = v / (1.0f + metal::precise::exp(-v));
  if (ACT == 3) {
    const float z = metal::abs(v) * 0.7071067811865476f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * metal::precise::exp(-z * z);
    v = 0.5f * v * (1.0f + (v < 0.0f ? -e : e));
  }
  if (RES) v += float(res[size_t(r) * prm[5] + prm[6] + c]);
  dst[size_t(r) * prm[3] + prm[4] + c] = half(v);

// ===== layout_conv_depthwise
  // A depthwise k x k convolution (weights w[c][ky][kx], batch norm folded) with bias and activation. The input is
  // [H * W][ldi] from column offi, the output [Ho * Wo][ldo] from column offo.
  // prm = [H, W, C, ldi, offi, Ho, Wo, ldo, offo, k, stride, pad]; grid (C, Ho * Wo, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  const int H = prm[0], W = prm[1], C = prm[2], k = prm[9];
  const int oy = r / prm[6], ox = r % prm[6];
  float acc = float(bias[c]);
  for (int ky = 0; ky < k; ky++) {
    const int y = oy * prm[10] - prm[11] + ky;
    if (y < 0 || y >= H) continue;
    for (int kx = 0; kx < k; kx++) {
      const int x = ox * prm[10] - prm[11] + kx;
      if (x >= 0 && x < W) acc += float(src[size_t(y * W + x) * prm[3] + prm[4] + c]) * float(w[c * k * k + ky * k + kx]);
    }
  }
  if (ACT == 1) acc = metal::max(acc, 0.0f);
  dst[size_t(r) * prm[7] + prm[8] + c] = half(acc);

// ===== layout_pool_max
  // The stem's 2 x 2 max pool, stride 1, on the input padded with zeros right and below: dst[p][offd + c] = max over
  // the four neighbours (y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1) of src (outside the image: 0).
  // prm = [H, W, C, lds, ldd, offd]; grid (C, H * W, 1)
  const int c = int(thread_position_in_grid.x), p = int(thread_position_in_grid.y);
  const int H = prm[0], W = prm[1], y = p / W, x = p % W;
  float m = float(src[size_t(p) * prm[3] + c]);
  if (x + 1 < W) m = metal::max(m, float(src[size_t(p + 1) * prm[3] + c])); else m = metal::max(m, 0.0f);
  if (y + 1 < H) {
    m = metal::max(m, float(src[size_t(p + W) * prm[3] + c]));
    if (x + 1 < W) m = metal::max(m, float(src[size_t(p + W + 1) * prm[3] + c]));
  } else {
    m = metal::max(m, 0.0f);
  }
  dst[size_t(p) * prm[4] + prm[5] + c] = half(m);

// ===== layout_copy_upsample
  // dst[y * W + x][offd + c] = src[(y / UP) * (W / UP) + x / UP][offs + c] (UP 1: a copy, UP 2: nearest upsampling).
  // H, W are the destination's. prm = [H, W, C, lds, offs, ldd, offd]; grid (C, H * W, 1)
  const int c = int(thread_position_in_grid.x), p = int(thread_position_in_grid.y);
  const int W = prm[1], y = p / W, x = p % W;
  dst[size_t(p) * prm[5] + prm[6] + c] = src[size_t((y / UP) * (W / UP) + x / UP) * prm[3] + prm[4] + c];

// ===== layout_add_rows
  // out[r][c] = x[r][c] + y[r][c] for r < rows (the rest zero). prm = [rows, C, ldx, ldy, ldo, rows to write]; grid (C, rows to write, 1)
  const int c = int(thread_position_in_grid.x), r = int(thread_position_in_grid.y);
  out[size_t(r) * prm[4] + c] = r < prm[0] ? half(float(x[size_t(r) * prm[2] + c]) + float(y[size_t(r) * prm[3] + c])) : half(0.0f);

// ===== layout_layernorm
  // out = LayerNorm(m y + bias (+ res)) * gamma + beta over 256 values (eps 1e-5), for rows < prm[0]; the others are
  // zero. m = mask[r] when MASK (else 1). One simdgroup per row. prm = [n, ldy, ldr, ldo]; grid (32, rows, 1) tg (32, 1, 1)
  const int r = int(threadgroup_position_in_grid.y), t = int(thread_index_in_threadgroup);
  if (r >= prm[0]) {
    for (int i = 0; i < 8; i++) out[size_t(r) * prm[3] + t + 32 * i] = half(0.0f);
    return;
  }
  const float m = MASK ? mask[r] : 1.0f;
  float v[8];
  float s = 0.0f;
  for (int i = 0; i < 8; i++) {
    const int c = t + 32 * i;
    v[i] = m * float(y[size_t(r) * prm[1] + c]) + float(bias[c]);
    if (RES) v[i] += float(res[size_t(r) * prm[2] + c]);
    s += v[i];
  }
  const float mean = simd_sum(s) * (1.0f / 256.0f);
  float q = 0.0f;
  for (int i = 0; i < 8; i++) {
    v[i] -= mean;
    q += v[i] * v[i];
  }
  const float inv = metal::precise::rsqrt(simd_sum(q) * (1.0f / 256.0f) + 1e-5f);
  for (int i = 0; i < 8; i++) {
    const int c = t + 32 * i;
    out[size_t(r) * prm[3] + c] = half(v[i] * inv * float(g[c]) + float(b[c]));
  }

// ===== layout_attention
  // Softmax attention of 8 heads of 32 over N <= 640 rows (no mask), q, k, v as rows of 256 values from their own
  // offsets: out[r][h * 32 + d] = sum_j softmax_j(q_r . k_j / sqrt 32) v_j[d]. One threadgroup per (row, head).
  // prm = [N, ldq, ldk, ldv, ldo]; grid (128, N, 8) tg (128, 1, 1)
  const int t = int(thread_index_in_threadgroup), r = int(threadgroup_position_in_grid.y);
  const int h = int(threadgroup_position_in_grid.z), N = prm[0];
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float qs[32], s[640], red[8], part[128];
  if (t < 32) qs[t] = float(q[size_t(r) * prm[1] + h * 32 + t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (int j = t; j < N; j += 128) {
    float d = 0.0f;
    const device half* kr = k + size_t(j) * prm[2] + h * 32;
    for (int i = 0; i < 32; i++) d += qs[i] * float(kr[i]);
    d *= 0.17677669529663687f;
    s[j] = d;
    mx = metal::max(mx, d);
  }
  mx = simd_max(mx);
  if (thread_index_in_simdgroup == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = metal::max(metal::max(red[0], red[1]), metal::max(red[2], red[3]));
  float sum = 0.0f;
  for (int j = t; j < N; j += 128) {
    const float e = metal::precise::exp(s[j] - mx);
    s[j] = e;
    sum += e;
  }
  sum = simd_sum(sum);
  if (thread_index_in_simdgroup == 0) red[4 + sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = red[4] + red[5] + red[6] + red[7];
  const int d = t % 32;
  float acc = 0.0f;
  for (int j = t / 32; j < N; j += 4) acc += s[j] * float(v[size_t(j) * prm[3] + h * 32 + d]);
  part[t] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 32) out[size_t(r) * prm[4] + h * 32 + t] = half((part[t] + part[t + 32] + part[t + 64] + part[t + 96]) / sum);

// ===== layout_deform_sample
  // Multi-scale deformable attention's sampling: for query q and head h (32 channels), the 12 points (3 levels x 4) at
  // reference (cx, cy) + offset / 4 * (w, h) / 2, bilinear in the level's map (zeros outside), weighted by the softmax of
  // the head's 12 logits. `ow` rows: 192 offsets ((h * 3 + level) * 4 + point) * 2 + {x, y}, then 96 logits (h * 12 + level * 4
  // + point). value rows are the 3 levels one after the other, 256 values (8 heads of 32).
  // prm = [ldow, H0, W0, S0, H1, W1, S1, H2, W2, S2]; rect float [Q][4] = (cx, cy, w, h); grid (256, Q, 1)
  const int cc = int(thread_position_in_grid.x), q = int(thread_position_in_grid.y), h = cc / 32;
  const device half* row = ow + size_t(q) * prm[0];
  float a[12], mx = -INFINITY;
  for (int i = 0; i < 12; i++) {
    a[i] = float(row[192 + h * 12 + i]);
    mx = metal::max(mx, a[i]);
  }
  float sum = 0.0f;
  for (int i = 0; i < 12; i++) {
    a[i] = metal::precise::exp(a[i] - mx);
    sum += a[i];
  }
  const float cx = rect[q * 4], cy = rect[q * 4 + 1], rw = rect[q * 4 + 2], rh = rect[q * 4 + 3];
  float acc = 0.0f;
  for (int l = 0; l < 3; l++) {
    const int H = prm[1 + 3 * l], W = prm[2 + 3 * l], S = prm[3 + 3 * l];
    for (int p = 0; p < 4; p++) {
      const int o = ((h * 3 + l) * 4 + p) * 2;
      const float lx = cx + float(row[o]) * 0.25f * rw * 0.5f, ly = cy + float(row[o + 1]) * 0.25f * rh * 0.5f;
      const float px = lx * W - 0.5f, py = ly * H - 0.5f;
      const float fx0 = metal::floor(px), fy0 = metal::floor(py);
      const int x0 = int(fx0), y0 = int(fy0);
      const float tx = px - fx0, ty = py - fy0;
      float val = 0.0f;
      for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
          const int x = x0 + dx, y = y0 + dy;
          if (x >= 0 && x < W && y >= 0 && y < H)
            val += (dx ? tx : 1.0f - tx) * (dy ? ty : 1.0f - ty) * float(value[size_t(S + y * W + x) * 256 + cc]);
        }
      }
      acc += a[l * 4 + p] * val;
    }
  }
  out[size_t(q) * 256 + cc] = half(acc / sum);

// ===== layout_query_heads
  // The encoder's class scores and quad logits of every position: cls = score head output + bias (25 values, float),
  // coord = box head output + bias + anchor (10 values; an invalid position's anchor is the largest float), and
  // score = the largest class value. prm = [rows, ldc, ldb]; grid (rows, 1, 1)
  const int r = int(thread_position_in_grid.x);
  if (r < prm[0]) {
    float best = -INFINITY;
    for (int c = 0; c < 25; c++) {
      const float v = float(cls_y[size_t(r) * prm[1] + c]) + float(cls_bias[c]);
      cls[r * 25 + c] = v;
      best = metal::max(best, v);
    }
    score[r] = best;
    for (int c = 0; c < 10; c++) coord[r * 10 + c] = float(box_y[size_t(r) * prm[2] + c]) + float(box_bias[c]) + anchor[r * 10 + c];
  }

// ===== layout_topk
  // The k = prm[1] largest of n = prm[0] scores, largest first, the lower index first among equals: idx[0..k).
  // One threadgroup of 1,024 threads (n <= 14,336) takes the largest k times. grid (1024, 1, 1) tg (1024, 1, 1)
  const int t = int(thread_index_in_threadgroup);
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  threadgroup float best_v[2][32];
  threadgroup int best_i[2][32];
  float v[14];
  for (int m = 0; m < 14; m++) v[m] = (t + 1024 * m < prm[0]) ? score[t + 1024 * m] : -INFINITY;
  for (int it = 0; it < prm[1]; it++) {
    float lv = v[0];
    int li = t;
    for (int m = 1; m < 14; m++) {
      if (v[m] > lv) { lv = v[m]; li = t + 1024 * m; }
    }
    const float mv = simd_max(lv);
    const int mi = simd_min(lv == mv ? li : 0x7fffffff);
    if (lane == 0) { best_v[it & 1][sg] = mv; best_i[it & 1][sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gv = best_v[it & 1][0];
    int gi = best_i[it & 1][0];
    for (int s = 1; s < 32; s++) {
      const float cv = best_v[it & 1][s];
      const int ci = best_i[it & 1][s];
      if (cv > gv || (cv == gv && ci < gi)) { gv = cv; gi = ci; }
    }
    if (t == 0) idx[it] = gi;
    if ((gi & 1023) == t) v[gi >> 10] = -INFINITY;
  }

// ===== layout_query_gather
  // The selected positions: target[q] = mem[idx[q]] (fp16, 256 values; rows >= k zero), quad[q] = coord[idx[q]] (10 floats).
  // prm = [k]; grid (256, rows, 1)
  const int c = int(thread_position_in_grid.x), q = int(thread_position_in_grid.y);
  const bool live = q < prm[0];
  target[q * 256 + c] = live ? mem[size_t(idx[q]) * 256 + c] : half(0.0f);
  if (live && c < 10) quad[q * 10 + c] = coord[idx[q] * 10 + c];

// ===== layout_reference_step
  // The decoder's reference quads (10 values, sigmoid space). INIT: quad = sigmoid(init). Otherwise one refinement:
  // quad = sigmoid(delta + bias + inverse_sigmoid(quad)), also stored as layer prm[2] of hist. Then pos[q][0..10) = quad (the
  // position head's input rows), rect[q] = (cx, cy, width, height) of the enclosing rectangle of the corner offsets.
  // prm = [n, ld, layer]; grid (n, 1, 1)
  const int q = int(thread_position_in_grid.x);
  if (q < prm[0]) {
    float r[10];
    for (int i = 0; i < 10; i++) {
      if (INIT) {
        r[i] = 1.0f / (1.0f + metal::precise::exp(-init[q * 10 + i]));
      } else {
        const float x = quad[q * 10 + i];
        const float x1 = metal::max(metal::clamp(x, 0.0f, 1.0f), 1e-5f), x2 = metal::max(1.0f - metal::clamp(x, 0.0f, 1.0f), 1e-5f);
        const float z = float(delta[size_t(q) * prm[1] + i]) + float(bias[i]) + metal::precise::log(x1 / x2);
        r[i] = 1.0f / (1.0f + metal::precise::exp(-z));
        hist[(prm[2] * prm[0] + q) * 10 + i] = r[i];
      }
      quad[q * 10 + i] = r[i];
      pos[q * 128 + i] = half(r[i]);
    }
    float xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
    for (int i = 0; i < 4; i++) {
      xmin = metal::min(xmin, r[2 + 2 * i] - 0.5f);
      xmax = metal::max(xmax, r[2 + 2 * i] - 0.5f);
      ymin = metal::min(ymin, r[3 + 2 * i] - 0.5f);
      ymax = metal::max(ymax, r[3 + 2 * i] - 0.5f);
    }
    rect[q * 4] = r[0];
    rect[q * 4 + 1] = r[1];
    rect[q * 4 + 2] = xmax - xmin;
    rect[q * 4 + 3] = ymax - ymin;
  }

// ===== layout_order_pair_scores
  // The reading-order heads' pairwise scores of the 300 queries: s[i][j] = q_i . k_j / 8 over 64 values (qk rows: q, then
  // k). ANTI: out = s[i][j] - s[j][i]; otherwise out = s[i][j] - 10,000 on the diagonal. prm = [n, ld]; grid (n, n, 1)
  const int j = int(thread_position_in_grid.x), i = int(thread_position_in_grid.y);
  float a = 0.0f, b = 0.0f;
  for (int d = 0; d < 64; d++) {
    a += float(qk[size_t(i) * prm[1] + d]) * float(qk[size_t(j) * prm[1] + 64 + d]);
    if (ANTI) b += float(qk[size_t(j) * prm[1] + d]) * float(qk[size_t(i) * prm[1] + 64 + d]);
  }
  out[i * prm[0] + j] = ANTI ? (a - b) * 0.125f : a * 0.125f - (i == j ? 10000.0f : 0.0f);

// ===== layout_order_adjacency
  // adj[i][j] = sigmoid(succ[i][j]) (0 on the diagonal) divided by max(row sum, 1). One threadgroup of 128 per row.
  // prm = [n]; grid (128, n, 1) tg (128, 1, 1)
  const int t = int(thread_index_in_threadgroup), i = int(threadgroup_position_in_grid.y), n = prm[0];
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float red[4];
  float sum = 0.0f;
  for (int j = t; j < n; j += 128) {
    const float v = i == j ? 0.0f : 1.0f / (1.0f + metal::precise::exp(-succ[i * n + j]));
    adj[i * n + j] = v;
    sum += v;
  }
  sum = simd_sum(sum);
  if (thread_index_in_simdgroup == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const float inv = 1.0f / metal::max(red[0] + red[1] + red[2] + red[3], 1.0f);
  for (int j = t; j < n; j += 128) adj[i * n + j] *= inv;

// ===== layout_order_product
  // out = scale * a b for n x n float matrices (scale = s[0]). prm = [n]; grid (n, n, 1)
  const int j = int(thread_position_in_grid.x), i = int(thread_position_in_grid.y), n = prm[0];
  float acc = 0.0f;
  for (int k = 0; k < n; k++) acc += a[i * n + k] * b[k * n + j];
  out[i * n + j] = acc * s[0];

// ===== layout_order_fuse
  // The relative order logits: closure = adj + p1 + p2; out = weight * (closure - closure^T) + relative. weight = wt[0].
  // prm = [n]; grid (n, n, 1)
  const int j = int(thread_position_in_grid.x), i = int(thread_position_in_grid.y), n = prm[0];
  const float cij = adj[i * n + j] + p1[i * n + j] + p2[i * n + j];
  const float cji = adj[j * n + i] + p1[j * n + i] + p2[j * n + i];
  out[i * n + j] = wt[0] * (cij - cji) + rel[i * n + j];
