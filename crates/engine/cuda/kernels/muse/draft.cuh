// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The DFlash2 draft's own steps (ports of the Metal engine's muse_ops.metal draft kernels and muse/draft/pass.rs): the
// tapped target rows, the two-tap grouped convolution, q / k preparation with the context ring, the selector's hidden
// projection and the top 16 candidates of each drafted row. Its products, norms and attention are the target's kernels.
#pragma once

// dst[row][col0 + c] = src[row][c] (a tapped target layer into the draft's feature rows)
__device__ __forceinline__ void draft_copy_cols(const MuseRowsP& p) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)p.rows * p.width) return;
    p.x[(i / p.width) * p.stride + p.col0 + i % p.width] = p.src[i];
}

// conv[t, ch] = (b0[ch] + c[t, 0, ch/g]) x[t, ch] + (t >= 1)(b1[ch] + c[t, 1, ch/g]) x[t-1, ch]; out = conv or out + conv
__device__ __forceinline__ void draft_conv(const MuseConvP& p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = p.width, groups = p.groups;
    if (i >= p.rows * width) return;
    const int row = i / width, ch = i % width, g = ch / p.group;
    const bf16* c = p.coef + (size_t)row * p.coef_stride + p.side * 2 * groups;
    float acc = (__bfloat162float(p.base[ch]) + __bfloat162float(c[g])) * __bfloat162float(p.x[i]);
    if (row >= 1) acc += (__bfloat162float(p.base[width + ch]) + __bfloat162float(c[groups + g])) * __bfloat162float(p.x[i - width]);
    const float r = bfr(acc);
    p.out[i] = p.accumulate ? __float2bfloat16_rn(__bfloat162float(p.out[i]) + r) : __float2bfloat16_rn(r);
}

// q / k: RMS norm over head_dim with weight, rope; k / v to the draft's ring (slot = position % slots). heads = 0 for
// context rows. Grid (rows, heads + kv_heads), 128 threads.
__device__ __forceinline__ void draft_prepare(const MuseDraftQkP& p) {
    __shared__ float tmp[4], row[HDIM];
    const int tok = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const int heads = p.heads, kv_heads = p.kv_heads;
    const bool isq = head < heads;
    const int kvh = head - heads, pos = p.pos0 + tok;
    const size_t slot = (size_t)kvh * p.slots + pos % p.slots;
    if (!isq) p.vc[slot * HDIM + t] = p.v[(tok * kv_heads + kvh) * HDIM + t];
    const float x = __bfloat162float(isq ? p.q[(tok * heads + head) * HDIM + t] : p.k[(tok * kv_heads + kvh) * HDIM + t]);
    float s = x * x;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((t & 31) == 0) tmp[t >> 5] = s;
    __syncthreads();
    const float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    float y = bfr(x / sqrtf(ss / (float)HDIM + p.eps)) * (isq ? p.qw[t] : p.kw[t]);
    y = bfr(y);
    row[t] = y;
    __syncthreads();
    const int i = t % 64;
    const float ang = (float)pos * powf(p.theta, -(float)i / 64.0f);
    float sn, c;
    sincosf(ang, &sn, &c);
    const float lo = row[i], hi = row[i + 64];
    y = t < 64 ? lo * c - hi * sn : hi * c + lo * sn;
    if (isq) p.q[(tok * heads + head) * HDIM + t] = __float2bfloat16_rn(y);
    else p.kc[slot * HDIM + t] = __float2bfloat16_rn(y);
}

// out[r][j] = bf16(sum_c W[j][c] x[r][c]) for a plain bf16 matrix (the selector's hidden projection), at most 16 rows.
// Grid n, 256 threads.
__device__ __forceinline__ void draft_projection(const MuseTopP& p) {
    __shared__ float red[16][8];
    const int j = blockIdx.x, t = threadIdx.x, k = p.k, rows = p.rows;
    float acc[16];
    for (int r = 0; r < 16; r++) acc[r] = 0.0f;
    for (int c = t; c < k; c += 256) {
        const float w = __bfloat162float(p.w[(size_t)j * k + c]);
        for (int r = 0; r < rows; r++) acc[r] += w * __bfloat162float(p.xb[(size_t)r * k + c]);
    }
    for (int r = 0; r < rows; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((t & 31) == 0) red[r][t >> 5] = v;
    }
    __syncthreads();
    if (t < rows) {
        float v = 0.0f;
        for (int w = 0; w < 8; w++) v += red[t][w];
        p.outb[(size_t)t * p.n + j] = __float2bfloat16_rn(v);
    }
}

// top 16 of each row of logits, best first (ties: the smaller id first). Stage 1: each of 1024 threads keeps its own top 16
// in [rows][1024][16]; stage 2: 16 rounds of a block argmax over the threads' heads.
__device__ __forceinline__ void draft_top_local(const MuseTopP& p) {
    const float* r = p.x + (size_t)blockIdx.x * p.vocab;
    float v[16];
    int id[16];
    for (int i = 0; i < 16; i++) { v[i] = -INFINITY; id[i] = 0x7fffffff; }
    for (int c = threadIdx.x; c < p.vocab; c += 1024) {
        const float a = r[c];
        if (a > v[15]) {
            int q = 15;
            while (q > 0 && a > v[q - 1]) { v[q] = v[q - 1]; id[q] = id[q - 1]; q--; }
            v[q] = a; id[q] = c;
        }
    }
    const size_t o = ((size_t)blockIdx.x * 1024 + threadIdx.x) * 16;
    for (int i = 0; i < 16; i++) { p.sv[o + i] = v[i]; p.si[o + i] = id[i]; }
}
__device__ __forceinline__ void draft_top_merge(const MuseTopP& p) {
    __shared__ float bv[32];
    __shared__ int bi[32], bt[32];
    __shared__ int win;
    const size_t o = ((size_t)blockIdx.x * 1024 + threadIdx.x) * 16;
    int head = 0;
    for (int round = 0; round < 16; round++) {
        float v = head < 16 ? p.sv[o + head] : -INFINITY;
        int id = head < 16 ? p.si[o + head] : 0x7fffffff, th = threadIdx.x;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, id, s), t2 = __shfl_xor_sync(0xffffffffu, th, s);
            if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; th = t2; }
        }
        if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = id; bt[threadIdx.x >> 5] = th; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = bv[0];
            int bid = bi[0], btt = bt[0];
            for (int w = 1; w < 32; w++) if (bv[w] > b || (bv[w] == b && bi[w] < bid)) { b = bv[w]; bid = bi[w]; btt = bt[w]; }
            p.ov[blockIdx.x * 16 + round] = b; p.oi[blockIdx.x * 16 + round] = bid; win = btt;
        }
        __syncthreads();
        if (threadIdx.x == win) head++;
        __syncthreads();
    }
}
