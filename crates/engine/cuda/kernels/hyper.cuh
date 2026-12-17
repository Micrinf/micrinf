// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The residual stream of a decode pass: the hyper-connection input norm, RMS norms, the token embedding and the per-layer
// embedding (PLE).
// Portions derived from Apple MLX (MIT license, Copyright (c) 2023 Apple Inc.; see NOTICE).
#pragma once

// hyper-connection input norm, one block per stream s: inv = 1/rms(hx[s]), hn[s H + i] = fp16(hx inv (1 + nw)),
// and the per-stream partials of the block inject bip[r][s] = bw[r][s H ...] . hn[s H ...] (bw null: none).
struct HnP
{
    const half* hx;
    const half* nw;
    const half* bw;
    half* hn;
    float* bip;
    float eps;
};
KERNEL void __launch_bounds__(256) hyper_norm(HnP p)
{
    PDL_START();
    constexpr int H = 2048;
    __shared__ float red[33];
    const int s = blockIdx.x, tid = threadIdx.x, row = blockIdx.y;
    const half* x = p.hx + (size_t)row * 4 * H + s * H;
    half* hno = p.hn + (size_t)row * 4 * H;
    float v[8], a = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        v[j] = __half2float(x[tid * 8 + j]);
        a += v[j] * v[j];
    }
    a = block_sum(a, red);
    const float inv = rsqrtf(a / H + p.eps);
    float hn[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int i = s * H + tid * 8 + j;
        half h = __float2half(v[j] * inv * (1.0f + __half2float(p.nw[i])));
        hno[i] = h;
        hn[j] = __half2float(h);
    }
    if (p.bw == nullptr)
        return;
    for (int r = 0; r < 4; ++r)
    {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            d += __half2float(p.bw[(size_t)r * 4 * H + s * H + tid * 8 + j]) * hn[j];
        d = block_sum(d, red);
        if (tid == 0)
            p.bip[row * 16 + r * 4 + s] = d;
    }
}

// ====================================================================================================== norms, embed
// Qwen4 RMSNorm of rows of `axis` values: y = fp16(x / rms(x) * (1 + w)); row r uses weight w[(r % wmod) * axis ...]
struct RmsP
{
    const half* x;
    const half* w;
    half* y;
    int axis;
    int wmod;
    float eps;
};
KERNEL void __launch_bounds__(256) rms_rows(RmsP p)
{
    PDL_START();
    __shared__ float red[33];
    const int r = blockIdx.x;
    const half* x = p.x + (size_t)r * p.axis;
    const half* w = p.w + (size_t)(r % p.wmod) * p.axis;
    float a = 0.0f;
    for (int i = threadIdx.x; i < p.axis; i += blockDim.x)
    {
        float v = __half2float(x[i]);
        a += v * v;
    }
    a = block_sum(a, red);
    float inv = rsqrtf(a / p.axis + p.eps);
    for (int i = threadIdx.x; i < p.axis; i += blockDim.x)
        p.y[(size_t)r * p.axis + i] = __float2half(__half2float(x[i]) * inv * (1.0f + __half2float(w[i])));
}

// residual bus of a new token: hx[s H + i] = row[i] for the 4 streams (H = 2048)
struct EmbedP
{
    const half* row;
    half* hx;
};
KERNEL void __launch_bounds__(256) embed(EmbedP p)
{
    PDL_START();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048)
        return;
    half v = p.row[blockIdx.y * 2048 + i];
#pragma unroll
    for (int s = 0; s < 4; ++s)
        p.hx[blockIdx.y * 8192 + s * 2048 + i] = v;
}

// ====================================================================================================== PLE
// gate (one block of 512 per stream s): g = sum(kn . qn) / sqrt(H); g = sqrt(max(|g|, 1e-6)) sign(g);
// gv[s H + i] = fp16(sigmoid(g) * val[i])
struct PleGateP
{
    const half* kn;
    const half* qn;
    const half* val;
    half* gv;
    float sq;
};
KERNEL void __launch_bounds__(512) ple_gate(PleGateP p0)
{
    PDL_START();
    PleGateP p = p0; // blockIdx.y = row
    p.kn += blockIdx.y * 8192;
    p.qn += blockIdx.y * 8192;
    p.val += blockIdx.y * 2048;
    p.gv += blockIdx.y * 8192;
    __shared__ float red[33];
    __shared__ float gsh;
    const int s = blockIdx.x, H = 2048;
    float t = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        t += __half2float(p.kn[s * H + i]) * __half2float(p.qn[s * H + i]);
    t = block_sum(t, red);
    if (threadIdx.x == 0)
    {
        float g = t / p.sq;
        float m = fmaxf(fabsf(g), 1e-6f);
        g = sqrtf(m) * (float)((g > 0.0f) - (g < 0.0f));
        float y = 1.0f / (1.0f + expf(fabsf(g)));
        gsh = g < 0.0f ? y : 1.0f - y;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        p.gv[s * H + i] = __float2half(gsh * __half2float(p.val[i]));
}

// short convolution (kernel 4, dilation 3) over [state (9 rows), gvn] + silu, out = gv + silu(cv), hx += out;
// new state = rows 1..9 of [state, gvn]
struct PleConvP
{
    const half* st;
    const half* gvn;
    const half* gv;
    const half* cw;
    half* hx;
    half* nst;
    const unsigned long long* tab; // non-null: [st, nst] (state slots of the pass row)
};
KERNEL void __launch_bounds__(256) ple_conv(PleConvP p0)
{
    PDL_START();
    PleConvP p = p0;
    if (p.tab != nullptr)
    {
        p.st = reinterpret_cast<const half*>(p.tab[0]);
        p.nst = reinterpret_cast<half*>(p.tab[1]);
    }
    const int HC = 8192;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC)
        return;
    half r0 = p.st[c], r3 = p.st[3 * HC + c], r6 = p.st[6 * HC + c], r9 = p.gvn[c];
    float acc = __half2float(p.cw[c * 4 + 0]) * __half2float(r0);
    acc = acc + __half2float(p.cw[c * 4 + 1]) * __half2float(r3);
    acc = acc + __half2float(p.cw[c * 4 + 2]) * __half2float(r6);
    acc = acc + __half2float(p.cw[c * 4 + 3]) * __half2float(r9);
    half cv = __float2half(acc);
    half o = __hadd(p.gv[c], hsilu(cv));
    p.hx[c] = __hadd(p.hx[c], o);
    for (int i = 0; i < 8; ++i)
        p.nst[i * HC + c] = p.st[(i + 1) * HC + c];
    p.nst[8 * HC + c] = r9;
}
