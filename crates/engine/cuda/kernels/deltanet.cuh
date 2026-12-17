// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The DeltaNet (Gated DeltaNet, linear attention) layer of a decode pass: the gated head norm, the recurrent step for one
// row, several rows of one sequence, merged sequences and batched rows.
// Portions derived from Apple MLX (MIT license, Copyright (c) 2023 Apple Inc.; see NOTICE).
#pragma once

// RMSNormGated of the DeltaNet head outputs (the DOUT staging as its own pass): for row r (blockIdx.y) and head h
// (blockIdx.x, one warp): x[r][i] = fp16(fp16(nw * fp16(o rinv)) sigmoid(z)), xsum[r][c] = its 16-value chunk sums in
// the staged order. Feeds qmv8_pre (exactly the arithmetic of qmv8_dout).
struct GnP
{
    const float* xf; // head outputs, rows of xrs
    const half* z;   // qkvz rows of zrs (z at zoff)
    const half* nw;
    half* x;         // rows of K
    float* xsum;     // rows of K / 16
    int K;
    int xrs;
    int zrs;
    int zoff;
    float eps;
};
KERNEL void __launch_bounds__(32) gated_norm(GnP p)
{
    PDL_START();
    __shared__ float xs[128];
    const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const float* xf = p.xf + (size_t)r * p.xrs;
    const half* z = p.z + (size_t)r * p.zrs;
    float v[4], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        v[j] = xf[h * 128 + lane * 4 + j];
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    float rinv = rsqrtf(ss / 128.0f + p.eps);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        int i = h * 128 + lane * 4 + j;
        half hn = __float2half(v[j] * rinv);
        hn = __hmul(p.nw[i & 127], hn);
        float zz = __half2float(z[p.zoff + i]);
        half o = __float2half(__half2float(hn) * sigf(zz));
        xs[lane * 4 + j] = __half2float(o);
        p.x[(size_t)r * p.K + i] = o;
    }
    __syncwarp();
    if (lane < 8)
    {
        const int c = h * 8 + lane;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            s += xs[lane * 16 + ((j + c) & 15)];
        p.xsum[(size_t)r * (p.K / 16) + c] = s;
    }
}

// ====================================================================================================== DeltaNet
// Gated DeltaNet decode step (Metal kDeltaStep): conv1d (K 4) + silu, conv-state shift, l2norm(q, k), beta =
// sigmoid(b), g = exp(-exp(A_log) softplus(a + dt_bias)), gated delta rule on the f32 state. Block (h, quarter):
// value head h (32), rows quarter * 32 .. + 32 of its 128. Writes o[h 128 + r] = fp16-rounded head output (before
// RMSNormGated, which the out_proj GEMV applies). NK 16, NV 32, DK = DV = 128, CD = 8192.
struct DeltaP
{
    const half* qkvz;
    const half* ba;
    const half* cst;
    const half* cw;
    const half* alog;
    const half* dtb;
    float* st;
    float* o;
    half* ncst;
    float eps;
    const unsigned long long* tab; // non-null: [state in, state out, conv state in, conv state out] of the pass row
};
__device__ __forceinline__ void delta_step_body(const DeltaP& p0);
KERNEL void __launch_bounds__(256) delta_step(DeltaP p0)
{
    delta_step_body(p0);
}
__device__ __forceinline__ void delta_step_body(const DeltaP& p0)
{
    PDL_START();
    DeltaP p = p0;
    const float* sti = p.st;
    if (p.tab != nullptr)
    {
        sti = reinterpret_cast<const float*>(p.tab[0]);
        p.st = reinterpret_cast<float*>(p.tab[1]);
        p.cst = reinterpret_cast<const half*>(p.tab[2]);
        p.ncst = reinterpret_cast<half*>(p.tab[3]);
    }
    constexpr int DK = 128, DV = 128, KD = 16 * DK, CD = 2 * KD + 32 * DV;
    const int h = blockIdx.x >> 2, qr = blockIdx.x & 3, hk = h >> 1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float qs[DK], ks[DK], vs[32], scal[2];
    for (int t = tid; t < 2 * DK + 32; t += blockDim.x)
    {
        int part = t < DK ? 0 : (t < 2 * DK ? 1 : 2);
        int j = part == 0 ? t : (part == 1 ? t - DK : t - 2 * DK);
        int c = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + qr * 32 + j);
        half s0 = p.cst[c], s1 = p.cst[CD + c], s2 = p.cst[2 * CD + c], xn = p.qkvz[c];
        float acc = __half2float(p.cw[c * 4 + 0]) * __half2float(s0) + __half2float(p.cw[c * 4 + 1]) * __half2float(s1)
            + __half2float(p.cw[c * 4 + 2]) * __half2float(s2) + __half2float(p.cw[c * 4 + 3]) * __half2float(xn);
        half co = __float2half(acc);
        half sgm = __float2half(1.0f / (1.0f + expf(-__half2float(co))));
        half y = __hmul(co, sgm);
        if (part == 2 || ((h & 1) == 0 && qr == 0))
        {
            p.ncst[c] = s1;
            p.ncst[CD + c] = s2;
            p.ncst[2 * CD + c] = xn;
        }
        if (part == 0)
            qs[j] = __half2float(y);
        else if (part == 1)
            ks[j] = __half2float(y);
        else
            vs[j] = __half2float(y);
    }
    __syncthreads();
    if (warp < 2)
    {
        float* t = warp == 0 ? qs : ks;
        float v0 = t[lane * 4], v1 = t[lane * 4 + 1], v2 = t[lane * 4 + 2], v3 = t[lane * 4 + 3];
        float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float rr = rsqrtf(ss / float(DK) + p.eps / float(DK));
        float inv = rsqrtf(float(DK));
        half scl = __float2half(warp == 0 ? inv * inv : inv);
        t[lane * 4] = __half2float(__hmul(__float2half(v0 * rr), scl));
        t[lane * 4 + 1] = __half2float(__hmul(__float2half(v1 * rr), scl));
        t[lane * 4 + 2] = __half2float(__hmul(__float2half(v2 * rr), scl));
        t[lane * 4 + 3] = __half2float(__hmul(__float2half(v3 * rr), scl));
    }
    else if (warp == 2 && lane == 0)
    {
        float b = __half2float(p.ba[h]), a = __half2float(p.ba[32 + h]);
        scal[0] = __half2float(__float2half(1.0f / (1.0f + expf(-b))));
        float xa = a + __half2float(p.dtb[h]);
        float sp = fmaxf(xa, 0.0f) + log1pf(expf(-fabsf(xa)));
        scal[1] = expf(-expf(__half2float(p.alog[h])) * sp);
    }
    __syncthreads();
    const float beta = scal[0], g = scal[1];
    const float4 kk = make_float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
    const float4 qq = make_float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
    float4 s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int r = qr * 32 + warp * 4 + i;
        s[i] = *reinterpret_cast<const float4*>(sti + ((size_t)h * DV + r) * DK + lane * 4);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int rl = warp * 4 + i, r = qr * 32 + rl;
        float4 v = s[i];
        v.x *= g;
        v.y *= g;
        v.z *= g;
        v.w *= g;
        float kv = warp_sum(v.x * kk.x + v.y * kk.y + v.z * kk.z + v.w * kk.w);
        float delta = (vs[rl] - kv) * beta;
        v.x += kk.x * delta;
        v.y += kk.y * delta;
        v.z += kk.z * delta;
        v.w += kk.w * delta;
        float out = warp_sum(v.x * qq.x + v.y * qq.y + v.z * qq.z + v.w * qq.w);
        *reinterpret_cast<float4*>(p.st + ((size_t)h * DV + r) * DK + lane * 4) = v;
        if (lane == 0)
            p.o[h * DV + r] = __half2float(__float2half(out));
    }
}

// delta_step for the R rows of a multi-row pass in one kernel: the f32 state stays in registers from row to row
// (read once), the conv window in registers; row r reads its inputs at qkvz + r 12288, ba + r 64, writes o + r 4096
// and its states to the slots of table row r (p.tab + r tstride: [state in, state out, conv in, conv out]; row 0's
// state out is the current slot, updated in place). Per row exactly the arithmetic of delta_step.
__device__ __forceinline__ void delta_rows(const DeltaP& p, int tstride, int R)
{
    constexpr int DK = 128, DV = 128, KD = 16 * DK, CD = 2 * KD + 32 * DV;
    const int h = blockIdx.x >> 2, qr = blockIdx.x & 3, hk = h >> 1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float qs[DK], ks[DK], vs[32], scal[2];
    const unsigned long long* tab = p.tab;
    const float* sti = reinterpret_cast<const float*>(tab[0]);
    const half* cst = reinterpret_cast<const half*>(tab[2]);
    // this thread's conv channels (items t = tid, tid + 256 of the 288) and their windows
    constexpr int NT = 2;
    int cc[NT];
    bool own[NT], has[NT];
    int part_[NT], jj[NT];
    half w0[NT], w1[NT], w2[NT];
#pragma unroll
    for (int u = 0; u < NT; ++u)
    {
        int t = tid + 256 * u;
        has[u] = t < 2 * DK + 32;
        int part = t < DK ? 0 : (t < 2 * DK ? 1 : 2);
        int j = part == 0 ? t : (part == 1 ? t - DK : t - 2 * DK);
        part_[u] = part;
        jj[u] = j;
        cc[u] = part == 0 ? hk * DK + j : (part == 1 ? KD + hk * DK + j : 2 * KD + h * DV + qr * 32 + j);
        own[u] = part == 2 || ((h & 1) == 0 && qr == 0);
        if (has[u])
        {
            w0[u] = cst[cc[u]];
            w1[u] = cst[CD + cc[u]];
            w2[u] = cst[2 * CD + cc[u]];
        }
    }
    float4 s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int r = qr * 32 + warp * 4 + i;
        s[i] = *reinterpret_cast<const float4*>(sti + ((size_t)h * DV + r) * DK + lane * 4);
    }
#pragma unroll 1
    for (int row = 0; row < R; ++row)
    {
        const unsigned long long* tr_ = tab + (size_t)row * tstride;
        float* sto = reinterpret_cast<float*>(tr_[1]);
        half* ncst = reinterpret_cast<half*>(tr_[3]);
        const half* qkvz = p.qkvz + row * 12288;
        const half* ba = p.ba + row * 64;
        if (row > 0)
            __syncthreads(); // previous row done with qs / ks / vs / scal
#pragma unroll
        for (int u = 0; u < NT; ++u)
        {
            if (!has[u])
                continue;
            const int c = cc[u];
            half xn = qkvz[c];
            float acc = __half2float(p.cw[c * 4 + 0]) * __half2float(w0[u]) + __half2float(p.cw[c * 4 + 1]) * __half2float(w1[u])
                + __half2float(p.cw[c * 4 + 2]) * __half2float(w2[u]) + __half2float(p.cw[c * 4 + 3]) * __half2float(xn);
            half co = __float2half(acc);
            half sgm = __float2half(1.0f / (1.0f + expf(-__half2float(co))));
            half y = __hmul(co, sgm);
            if (own[u])
            {
                ncst[c] = w1[u];
                ncst[CD + c] = w2[u];
                ncst[2 * CD + c] = xn;
            }
            w0[u] = w1[u];
            w1[u] = w2[u];
            w2[u] = xn;
            if (part_[u] == 0)
                qs[jj[u]] = __half2float(y);
            else if (part_[u] == 1)
                ks[jj[u]] = __half2float(y);
            else
                vs[jj[u]] = __half2float(y);
        }
        __syncthreads();
        if (warp < 2)
        {
            float* t = warp == 0 ? qs : ks;
            float v0 = t[lane * 4], v1 = t[lane * 4 + 1], v2 = t[lane * 4 + 2], v3 = t[lane * 4 + 3];
            float ss = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            float rr = rsqrtf(ss / float(DK) + p.eps / float(DK));
            float inv = rsqrtf(float(DK));
            half scl = __float2half(warp == 0 ? inv * inv : inv);
            t[lane * 4] = __half2float(__hmul(__float2half(v0 * rr), scl));
            t[lane * 4 + 1] = __half2float(__hmul(__float2half(v1 * rr), scl));
            t[lane * 4 + 2] = __half2float(__hmul(__float2half(v2 * rr), scl));
            t[lane * 4 + 3] = __half2float(__hmul(__float2half(v3 * rr), scl));
        }
        else if (warp == 2 && lane == 0)
        {
            float b = __half2float(ba[h]), a = __half2float(ba[32 + h]);
            scal[0] = __half2float(__float2half(1.0f / (1.0f + expf(-b))));
            float xa = a + __half2float(p.dtb[h]);
            float sp = fmaxf(xa, 0.0f) + log1pf(expf(-fabsf(xa)));
            scal[1] = expf(-expf(__half2float(p.alog[h])) * sp);
        }
        __syncthreads();
        const float beta = scal[0], g = scal[1];
        const float4 kk = make_float4(ks[lane * 4], ks[lane * 4 + 1], ks[lane * 4 + 2], ks[lane * 4 + 3]);
        const float4 qq = make_float4(qs[lane * 4], qs[lane * 4 + 1], qs[lane * 4 + 2], qs[lane * 4 + 3]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int rl = warp * 4 + i, r = qr * 32 + rl;
            float4 v = s[i];
            v.x *= g;
            v.y *= g;
            v.z *= g;
            v.w *= g;
            float kv = warp_sum(v.x * kk.x + v.y * kk.y + v.z * kk.z + v.w * kk.w);
            float delta = (vs[rl] - kv) * beta;
            v.x += kk.x * delta;
            v.y += kk.y * delta;
            v.z += kk.z * delta;
            v.w += kk.w * delta;
            float out = warp_sum(v.x * qq.x + v.y * qq.y + v.z * qq.z + v.w * qq.w);
            *reinterpret_cast<float4*>(sto + ((size_t)h * DV + r) * DK + lane * 4) = v;
            s[i] = v;
            if (lane == 0)
                p.o[row * 4096 + h * DV + r] = __half2float(__float2half(out));
        }
    }
}
struct DeltaRowsP
{
    DeltaP d;
    int tstride;
};
KERNEL void __launch_bounds__(256) delta_rows_r2(DeltaRowsP p)
{
    PDL_START();
    delta_rows(p.d, p.tstride, 2);
}
KERNEL void __launch_bounds__(256) delta_rows_r3(DeltaRowsP p)
{
    PDL_START();
    delta_rows(p.d, p.tstride, 3);
}
KERNEL void __launch_bounds__(256) delta_rows_r4(DeltaRowsP p)
{
    PDL_START();
    delta_rows(p.d, p.tstride, 4);
}

// Merged passes with drafts (run/merged.rs): the rows of a pass are grouped by sequence (a group's rows are
// consecutive; prm row r: [5] = row index in its group, [6] = rows of the group). Block row r = blockIdx.y: the first
// row of a group runs delta_rows over the group's rows (its own states from the table rows, row 0's state in place,
// later rows into their scratch slots), the other rows return. Per row exactly the arithmetic of delta_step.
struct DeltaMultiP
{
    DeltaP d;
    const int* prm;
    int tstride;
};
KERNEL void __launch_bounds__(256) delta_multi(DeltaMultiP p)
{
    PDL_START();
    const int r = blockIdx.y;
    const int* prm = p.prm + r * 8;
    if (prm[5] != 0)
        return;
    DeltaP d = p.d;
    d.qkvz += (size_t)r * 12288;
    d.ba += (size_t)r * 64;
    d.o += (size_t)r * 4096;
    d.tab += (size_t)r * p.tstride;
    delta_rows(d, p.tstride, prm[6]);
}

// Batched decode (rows of different sequences): delta_step for row r = blockIdx.y, each row with its own states (table
// row p.tab + r tstride: [state in, state out, conv in, conv out]); exactly delta_step per row.
KERNEL void __launch_bounds__(256) delta_batch(DeltaRowsP p)
{
    DeltaP d = p.d;
    const int r = blockIdx.y;
    d.qkvz += (size_t)r * 12288;
    d.ba += (size_t)r * 64;
    d.o += (size_t)r * 4096;
    d.tab += (size_t)r * p.tstride;
    delta_step_body(d);
}
