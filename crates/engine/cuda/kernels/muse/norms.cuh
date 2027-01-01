// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The embedding, RMS norms, the rotations of the products' inputs (blockwise H512 of signs * x, then INT8 codes and one
// step per piece), the soft cap and the greedy pick of the head. Ports of the Metal engine's kernels/muse_ops.metal and
// muse_trellis.metal. The norm sums are taken in the order of the 256-thread kernels everywhere, so a row's bits do not
// depend on the kernel that computes it.
#pragma once

// ---- embedding: row ids[tok] of the 8-bit C8 matrix ([row][52 segments][32 words], host memory mapped into the GPU),
// blockwise H512, times the signs, bf16; then the weight-less RMS norm (raw = 1: without it, the draft's block). 256
// threads per row.
__device__ __forceinline__ void embed_rows(const MuseEmbedP& p) {
    __shared__ uint32_t words[52 * 32];
    __shared__ float buf[512];
    __shared__ float tmp[8];
    const int k = p.k;
    const int tok = blockIdx.x, t = threadIdx.x, row = p.ids[tok], segs = k / 128;
    for (int i = t; i < segs * 32; i += 256) words[i] = p.words[(size_t)row * segs * 32 + i];
    const float sc = p.scale[row];
    __syncthreads();
    float ss = 0.0f;
    for (int b = 0; b < k / 512; b++) {
        for (int i = t; i < 512; i += 256) {
            const int col = b * 512 + i, g = col / 128, tt = col % 128;
            const uint32_t* sw = words + g * 32;
            const uint32_t q = 8 * tt;
            const uint64_t v = (uint64_t)sw[q >> 5] | ((uint64_t)sw[((q >> 5) + 1) & 31] << 32);
            const uint32_t m = mix<1>((uint32_t)(v >> (q & 31)) & 0xFFFFu);
            const float c = __half2float(__hadd(__ushort_as_half(m & 0xFFFF), __ushort_as_half(m >> 16)));
            buf[i] = c * sc;
        }
        __syncthreads();
        for (int len = 1; len < 512; len <<= 1) {
            const int i = (t / len) * 2 * len + t % len;
            const float a = buf[i], c = buf[i + len];
            buf[i] = a + c;
            buf[i + len] = a - c;
            __syncthreads();
        }
        for (int i = t; i < 512; i += 256) {
            const bf16 v = __float2bfloat16_rn(buf[i] * (float)p.signs[b * 512 + i]);
            p.out[(size_t)tok * k + b * 512 + i] = v;
            const float f = __bfloat162float(v);
            ss += f * f;
        }
        __syncthreads();
    }
    if (p.raw) return;
    const float all = block_sum256(ss, tmp);
    const float inv = 1.0f / sqrtf(all / (float)k + p.eps);
    for (int i = t; i < k; i += 256) {
        const size_t at = (size_t)tok * k + i;
        p.out[at] = __float2bfloat16_rn(__bfloat162float(p.out[at]) * inv);
    }
}

// y = x * rsqrt(mean(x^2) + eps) * w; a block of 256 per row
__device__ __forceinline__ void norm_rows(const MuseNormP& p) {
    __shared__ float tmp[8];
    const size_t r = blockIdx.x;
    const int k = p.k;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < k; c += 256) { const float v = __bfloat162float(p.x[r * k + c]); ss += v * v; }
    const float inv = 1.0f / sqrtf(block_sum256(ss, tmp) / (float)k + p.eps);
    for (int c = threadIdx.x; c < k; c += 256) p.out[r * k + c] = __float2bfloat16_rn(__bfloat162float(p.x[r * k + c]) * inv * p.w[c]);
}

// h = h + bf16(norm(x) * w) (the last layer's residual; h = out)
__device__ __forceinline__ void norm_add(const MuseNormP& p) {
    __shared__ float tmp[8];
    const size_t r = blockIdx.x;
    const int k = p.k;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < k; c += 256) { const float v = __bfloat162float(p.x[r * k + c]); ss += v * v; }
    const float inv = 1.0f / sqrtf(block_sum256(ss, tmp) / (float)k + p.eps);
    for (int c = threadIdx.x; c < k; c += 256) {
        const float nrm = bfr(__bfloat162float(p.x[r * k + c]) * inv * p.w[c]);
        p.out[r * k + c] = __float2bfloat16_rn(__bfloat162float(p.out[r * k + c]) + nrm);
    }
}

// ---- rotations split over the 512-column blocks of a row (one block of 256 threads each): each block does its own H512
// and publishes its |max|; the last block of a piece to finish quantizes the whole piece (codes, step). The numbers are
// those of a single-block rotation. `xr` f32 [rows][k] scratch, `amax` / `cnt` [pieces][ld] zeroed, reset by the last
// block. (The one-row rotations: faster than the warp kernel there.)
__device__ __forceinline__ void rot512_finish(float* buf, float* tmp, int blk, int k, int row, int ldS, float* xr, unsigned* amax,
                                              unsigned* cnt, int8_t* xq, float* steps) {
    const int t = threadIdx.x;
    __syncthreads();
    for (int len = 1; len < 512; len <<= 1) {
        const int i = (t / len) * 2 * len + t % len;
        const float a = buf[i], c = buf[i + len];
        buf[i] = a + c;
        buf[i + len] = a - c;
        __syncthreads();
    }
    const size_t base = (size_t)row * k + blk * 512;
    xr[base + t] = buf[t];
    xr[base + t + 256] = buf[t + 256];
    __threadfence();  // every thread's columns are visible before the block reports in
    float m = fmaxf(fabsf(buf[t]), fabsf(buf[t + 256]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) tmp[t >> 5] = m;
    __syncthreads();
    const int piece = blk / 13, pb = piece * 13, nb = min(13, k / 512 - pb);
    __shared__ bool last;
    if (t == 0) {
        float mm = 0.0f;
        for (int i = 0; i < 8; i++) mm = fmaxf(mm, tmp[i]);
        atomicMax(amax + piece * ldS + row, __float_as_uint(mm));
        __threadfence();
        last = atomicAdd(cnt + piece * ldS + row, 1u) == (unsigned)nb - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float mx = __uint_as_float(atomicAdd(amax + piece * ldS + row, 0u));
    const float st = fmaxf(__fdiv_rn(mx, 127.0f), 1e-30f), inv = __fdiv_rn(1.0f, st);
    const size_t p0 = (size_t)row * k + pb * 512;
    const int width = nb * 512;
    const float4* src = reinterpret_cast<const float4*>(xr + p0);
    for (int i = t; i < width / 4; i += 256) {
        const float4 v = __ldcg(src + i);
        char4 c;
        c.x = (signed char)fminf(fmaxf(rintf(__fmul_rn(v.x, inv)), -127.0f), 127.0f);
        c.y = (signed char)fminf(fmaxf(rintf(__fmul_rn(v.y, inv)), -127.0f), 127.0f);
        c.z = (signed char)fminf(fmaxf(rintf(__fmul_rn(v.z, inv)), -127.0f), 127.0f);
        c.w = (signed char)fminf(fmaxf(rintf(__fmul_rn(v.w, inv)), -127.0f), 127.0f);
        reinterpret_cast<char4*>(xq + p0)[i] = c;
    }
    if (t == 0) {
        steps[piece * ldS + row] = st;
        amax[piece * ldS + row] = 0u;
        cnt[piece * ldS + row] = 0u;
    }
}

// [hout = x + bf16(norm(a) * wpost)] (a != null; else h = x, not written), xn = bf16(rms_norm(h) * w), x' -> xq.
// Grid (13, rows), 256 threads; every block reads the whole row for the two sums, writes its 512 columns of hout.
__device__ __forceinline__ void rotate_norm_split(const MuseRotP& p) {
    __shared__ float buf[512];
    __shared__ float tmp[8];
    const int k = p.k;
    const int t = threadIdx.x, blk = blockIdx.x, row = blockIdx.y;
    const bf16* hr = p.x + (size_t)row * k;
    const bf16* a = p.a;
    float inva = 0.0f;
    if (a) {
        const bf16* ar = a + (size_t)row * k;
        float ss = 0.0f;
        for (int c = t; c < k; c += 256) { const float x = __bfloat162float(ar[c]); ss += x * x; }
        inva = 1.0f / sqrtf(block_sum256(ss, tmp) / (float)k + p.peps);
    }
    auto hval = [&](int c) -> float {
        if (!a) return __bfloat162float(hr[c]);
        const float nrm = bfr(__bfloat162float(a[(size_t)row * k + c]) * inva * p.wpost[c]);
        return bfr(__bfloat162float(hr[c]) + nrm);
    };
    float ss = 0.0f;
    for (int c = t; c < k; c += 256) { const float x = hval(c); ss += x * x; }
    const float inv = 1.0f / sqrtf(block_sum256(ss, tmp) / (float)k + p.eps);
    for (int i = t; i < 512; i += 256) {
        const int c = blk * 512 + i;
        const float hv = hval(c);
        if (a) p.hout[(size_t)row * k + c] = __float2bfloat16_rn(hv);
        buf[i] = bfr(hv * inv * p.w[c]) * (float)p.signs[c];
    }
    rot512_finish(buf, tmp, blk, k, row, p.ld, p.xr, p.amax, p.cnt, p.xq, p.steps);
}

// x' of x (g == null) or of silu(g) * x. Grid (k / 512, rows), 256 threads.
__device__ __forceinline__ void rotate_split(const MuseRotP& p) {
    __shared__ float buf[512];
    __shared__ float tmp[8];
    const int k = p.k;
    const int t = threadIdx.x, blk = blockIdx.x, row = blockIdx.y;
    for (int i = t; i < 512; i += 256) {
        const size_t c = (size_t)row * k + blk * 512 + i;
        float val;
        if (p.g) {
            const float aa = __bfloat162float(p.g[c]);
            val = bfr(bfr(aa / (1.0f + expf(-aa))) * __bfloat162float(p.x[c]));
        } else {
            val = __bfloat162float(p.x[c]);
        }
        buf[i] = val * (float)p.signs[blk * 512 + i];
    }
    rot512_finish(buf, tmp, blk, k, row, p.ld, p.xr, p.amax, p.cnt, p.xq, p.steps);
}

// ---- warp rotations (passes of several rows). One block per (piece, row), one warp per 512-column block of the piece: a
// lane holds columns 16 lane .. 16 lane + 15 of its block; H512 stages 1..8 inside the lane, 16..256 by shfl_xor (the same
// butterflies as the split kernels, so the same bits); block-wide reductions only for the norm sums and the piece's |max|.
// mode 0: x' of x; 1: x' of silu(g) * x; 2: [hout = x + bf16(norm(a) * wpost)] then rms_norm(h) * w (one piece).
__device__ __forceinline__ void fwht512_warp(float* v, int lane) {
#pragma unroll
    for (int len = 1; len < 16; len <<= 1)
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (!(j & len)) { const float a = v[j], b = v[j + len]; v[j] = a + b; v[j + len] = a - b; }
#pragma unroll
    for (int lb = 1; lb < 32; lb <<= 1) {
        const bool upper = lane & lb;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], lb);
            v[j] = upper ? o - v[j] : v[j] + o;
        }
    }
}
// block_sum256's order inside a larger block: warps 0..7 reduce, the sum of red[0..7] in order
__device__ __forceinline__ float block_sum256_of(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0 && threadIdx.x < 256) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < 8; i++) s += red[i];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float block_max_w(float x, float* red, int nw) {
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < nw; i++) s = fmaxf(s, red[i]);
    __syncthreads();
    return s;
}
__device__ __forceinline__ void rotate_warps(const MuseRotP& p) {
    __shared__ float red[13];
    const int k = p.k;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, row = blockIdx.y;
    const int first = blockIdx.x * 6656, col0 = first + warp * 512 + lane * 16;
    const size_t at = (size_t)row * k + col0;
    const bf16* x = p.x;
    const bf16* a = p.a;
    float v[16];
    if (p.mode == 2) {
        // h (and the residual add): the whole row is this piece (k = 6656). The two sums of squares are taken exactly as
        // the 256-thread kernels take them (thread t < 256 adds columns t, t + 256, ..., then the same warp and block
        // reductions), so the norms have the same bits.
        const size_t r0 = (size_t)row * k;
        float hv[16];
        float inva = 0.0f;
        if (a) {
            float ss = 0.0f;
            if (threadIdx.x < 256) for (int c = threadIdx.x; c < k; c += 256) { const float t = __bfloat162float(a[r0 + c]); ss += t * t; }
            inva = 1.0f / sqrtf(block_sum256_of(ss, red) / (float)k + p.peps);
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const float nrm = bfr(__bfloat162float(a[at + j]) * inva * p.wpost[col0 + j]);
                hv[j] = bfr(__bfloat162float(x[at + j]) + nrm);
                p.hout[at + j] = __float2bfloat16_rn(hv[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) hv[j] = __bfloat162float(x[at + j]);
        }
        float ss = 0.0f;
        if (threadIdx.x < 256)
            for (int c = threadIdx.x; c < k; c += 256) {
                float h2;
                if (a) h2 = bfr(__bfloat162float(x[r0 + c]) + bfr(__bfloat162float(a[r0 + c]) * inva * p.wpost[c]));
                else h2 = __bfloat162float(x[r0 + c]);
                ss += h2 * h2;
            }
        const float inv = 1.0f / sqrtf(block_sum256_of(ss, red) / (float)k + p.eps);
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = bfr(hv[j] * inv * p.w[col0 + j]) * (float)p.signs[col0 + j];
    } else {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            float val;
            if (p.mode == 1) {
                const float aa = __bfloat162float(p.g[at + j]);
                val = bfr(bfr(aa / (1.0f + expf(-aa))) * __bfloat162float(x[at + j]));
            } else {
                val = __bfloat162float(x[at + j]);
            }
            v[j] = val * (float)p.signs[col0 + j];
        }
    }
    fwht512_warp(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) m = fmaxf(m, fabsf(v[j]));
    m = block_max_w(m, red, nw);
    const float st = fmaxf(__fdiv_rn(m, 127.0f), 1e-30f), inv = __fdiv_rn(1.0f, st);
    char4 c[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        c[j].x = (signed char)fminf(fmaxf(rintf(__fmul_rn(v[4 * j + 0], inv)), -127.0f), 127.0f);
        c[j].y = (signed char)fminf(fmaxf(rintf(__fmul_rn(v[4 * j + 1], inv)), -127.0f), 127.0f);
        c[j].z = (signed char)fminf(fmaxf(rintf(__fmul_rn(v[4 * j + 2], inv)), -127.0f), 127.0f);
        c[j].w = (signed char)fminf(fmaxf(rintf(__fmul_rn(v[4 * j + 3], inv)), -127.0f), 127.0f);
    }
    *reinterpret_cast<int4*>(p.xq + at) = *reinterpret_cast<int4*>(c);
    if (threadIdx.x == 0) p.steps[blockIdx.x * p.ld + row] = st;
}

// ---- the head
__device__ __forceinline__ void head_softcap(const MuseHeadP& p) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < (size_t)p.n) p.logits[i] = p.cap * tanhf(p.logits[i] * p.mult / p.cap);
}

// banned tokens: logits[row][ids[i]] = -inf for i < *count (ids = p.out, count = p.step: device data, so a captured pass
// sees the list of the generation that replays it). Grid rows, 256 threads.
__device__ __forceinline__ void head_ban(const MuseHeadP& p) {
    float* x = p.logits + (size_t)blockIdx.x * p.vocab;
    const int n = *p.step;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[p.out[i]] = -INFINITY;
}

// greedy: argmax of each row (first index of the maximum) -> out[row] and, when `hist`, hist[*step + row]
__device__ __forceinline__ void head_argmax(const MuseHeadP& p) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* x = p.logits + (size_t)blockIdx.x * p.vocab;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < p.vocab; i += blockDim.x) {
        const float v = x[i];
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, best, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > best || (v2 == best && i2 < idx)) { best = v2; idx = i2; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x / 32); w++)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        if (idx >= p.vocab) idx = 0;  // (a row of NaNs: no index won; a valid token id all the same)
        p.out[blockIdx.x] = idx;
        if (p.hist) p.hist[*p.step + blockIdx.x] = idx;
    }
}
