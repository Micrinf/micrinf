// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Dense projections of a decode pass: the affine INT8 matrix-vector product with its staged variants (qmv8, modes M_*; R input
// rows share every weight load) and the FP16 GEMV (gemv16).
// Portions derived from Apple MLX (MIT license, Copyright (c) 2023 Apple Inc.; see NOTICE).
#pragma once

// ====================================================================================================== INT8 GEMV
// y = W x for MLX affine INT8 g128 weights (w u8 [N][K], s / b fp16 [N][K / 128]: w = s q + b), with an input
// transform (staged into shared memory as float, or read directly) and an epilogue per MODE:
//   DIRECT  x (read from global memory)              -> y[N]
//   PLAIN   x (staged)                               -> y[N]
//   INJECT(_D) x                                     -> hx[s N + r] += fp16(fp16(y_r) * inj[s])   (out_proj / o_proj)
//   SWIGLU  silu(x[i]) * x[K + i]                    -> y[N]                                       (shared expert down)
//   HUP     silu(x / 4) (x = dn)                     -> mixed[c] = mean_s sigmoid(up[s H + c]) * hn[s H + c]
//                                                       (hn in p.hx); y2 = inj[r] = 2 sigmoid(bi[r] / 4) with bi[r]
//                                                       the sum of the 4 per-stream partials p.bi[r][s]
//   DOUT    RMSNormGated(o, z) of the DeltaNet heads -> as INJECT                                 (DeltaNet out_proj)
//   ADDE    x (direct)                               -> y[N] = fp16(y) + e[N]   (MTP fc_hidden + the tiled embedding)
// R input rows share every weight load (multi-row verify / MTP): row r reads x + r xrs and writes y + r yrs (and the
// per-row side inputs); its arithmetic is exactly that of R = 1.
// Rows of W are processed in groups of 4 (one group per LANES lanes; SPLIT warps share a group and split K).
enum
{
    M_PLAIN = 0,
    M_INJECT = 1,
    M_SWIGLU = 2,
    M_HUP = 4,
    M_DOUT = 5,
    M_DIRECT = 6,
    M_INJECT_D = 7,
    M_ADDE = 8,
    M_PRE = 9, // as INJECT, x (fp16) and its 16-value chunk sums (p.xf, rows of K / 16) precomputed (gated_norm)
};

struct QmvP
{
    const uint8_t* w;
    const half* s;
    const half* b;
    const half* x;      // PLAIN / INJECT / SWIGLU / DIRECT: input; HUP: dn; DOUT: qkvz (z at zoff)
    const float* xf;    // DOUT: DeltaNet head outputs [K]
    const half* nw;     // DOUT: norm weight [128]
    const half* hx;     // HUP: hn [4 H] (hyper_norm output); ADDE: e
    const half* inj;    // INJECT / DOUT: inject weights [4]
    const half* bw;     // unused
    const float* bi;    // HUP: block inject partials [4 rows][4 streams] (null: no inj output)
    const float* inv_in; // unused
    half* y;            // output (INJECT / DOUT: the bus, updated in place)
    half* y2;           // HUP: inj [4]
    float* inv_out;     // unused
    int K;
    int N;
    int zoff;
    float eps;
    int xrs;            // input row stride (elements; DOUT: of xf, z rows use zrs)
    int yrs;            // output row stride (elements; INJECT / DOUT: bus rows)
    int zrs;            // DOUT: qkvz row stride
    int ers;            // ADDE: e row stride (0: one e for all rows)
    // trellis-coded weights (qmvt, dense_tr.cuh): w the words (rows4), s the F32 row scales, b the I8 column signs
    int tn;             // bits per 128-weight segment (512 .. 1024)
    int tmode;          // the MODE of the projection (qmvt picks its input staging and epilogue)
    int tlg;            // lanes per row group: 16, 32, 64, 128 or 256 (a group of 4 rows)
    int tpad;
    half* xr;           // tr_prerot / qmvm: the rotated input rows in the permuted layout (tr_xrs halves per row)
    int tr_xrs;
};

template <int MODE, bool SUM = true>
__device__ __forceinline__ void qmv_stage(const QmvP& p, int r, float* xs, float* xsum, float* red)
{
    const int K = p.K, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const half* x = p.x + (size_t)r * p.xrs;
    if (MODE == M_PLAIN || MODE == M_INJECT)
    {
        for (int i = tid * 8; i < K; i += blockDim.x * 8)
        {
            uint4 v = *reinterpret_cast<const uint4*>(x + i);
            const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float2 f = __half22float2(h[j]);
                xs[i + 2 * j] = f.x;
                xs[i + 2 * j + 1] = f.y;
            }
        }
    }
    else if (MODE == M_SWIGLU)
    {
        for (int i = tid; i < K; i += blockDim.x)
            xs[i] = __half2float(__hmul(hsilu(x[i]), x[K + i]));
    }
    else if (MODE == M_HUP)
    {
        for (int i = tid; i < K; i += blockDim.x)
        {
            half t = __hdiv(x[i], __float2half(4.0f));
            xs[i] = __half2float(hsilu(t));
        }
    }
    else if (MODE == M_DOUT)
    {
        const float* xf = p.xf + (size_t)r * p.xrs;
        const half* z = p.x + (size_t)r * p.zrs;
        const int nw = blockDim.x >> 5;
        for (int h = warp; h < K / 128; h += nw)
        {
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
                xs[i] = __half2float(__float2half(__half2float(hn) * sigf(zz)));
            }
        }
    }
    __syncthreads();
    if (!SUM)
        return;
    // sums of the 16-value chunks (the bias term of one lane's 16 products)
    for (int c = tid; c < K / 16; c += blockDim.x)
    {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            s += xs[c * 16 + ((j + c) & 15)];
        xsum[c] = s;
    }
    __syncthreads();
}

// Epilogue of the MODE class on the reduced rows of one 4-row group (rg of nrg groups): rows[r] its rows, acc[q][r]
// the sums of input row q.
template <int MODE, int R>
__device__ __forceinline__ void qmv_epi(const QmvP& p, const float (&acc)[R][4], const int (&rows)[4], int rg, int nrg)
{
#pragma unroll
    for (int q = 0; q < R; ++q)
    {
        half* y = p.y + (size_t)q * p.yrs;
        if (MODE == M_PLAIN || MODE == M_SWIGLU || MODE == M_DIRECT)
        {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                y[rows[r]] = __float2half(acc[q][r]);
        }
        else if (MODE == M_ADDE)
        {
            const half* e = p.hx + (size_t)q * p.ers;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                y[rows[r]] = __hadd(__float2half(acc[q][r]), e[rows[r]]);
        }
        else if (MODE == M_INJECT || MODE == M_DOUT || MODE == M_INJECT_D || MODE == M_PRE)
        {
            const half* inj = p.inj + q * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                half yv = __float2half(acc[q][r]);
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    half pr = __hmul(yv, inj[s]);
                    size_t o = (size_t)s * p.N + rows[r];
                    y[o] = __hadd(y[o], pr);
                }
            }
        }
        else if (MODE == M_HUP)
        {
            const int H = nrg, c = rg;
            const half* hn = p.hx + (size_t)q * 4 * H;
            half m = __float2half(0.0f);
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                half u = __float2half(acc[q][s]);
                half pr = __hmul(hsig(u), hn[s * H + c]);
                m = __hadd(pr, m);
            }
            y[c] = __hmul(m, __float2half(0.25f));
        }
    }
}

// HUP: inj = 2 sigmoid(bi / 4) of the per-stream partials (block 0, thread 0)
template <int R>
__device__ __forceinline__ void qmv_hup_bi(const QmvP& p)
{
    if (p.bi != nullptr && blockIdx.x == 0 && threadIdx.x == 0)
    {
        for (int q = 0; q < R; ++q)
            for (int r = 0; r < 4; ++r)
            {
                const float* bq = p.bi + q * 16;
                float b = bq[r * 4] + bq[r * 4 + 1] + bq[r * 4 + 2] + bq[r * 4 + 3];
                half t = __hdiv(__float2half(b), __float2half(4.0f));
                p.y2[q * 4 + r] = __hmul(__float2half(2.0f), hsig(t));
            }
    }
}

// W16 (evaluation: trellis-coded tensors decoded to FP16 at load): p.w holds FP16 weights [N][K], no group scales or
// biases; each row's dot is the plain sum of w x (the INT8 path's sc d + bb xg with sc = 1, bb = 0).
template <int MODE, int LANES, int SPLIT, int R, bool W16 = false>
__device__ __forceinline__ void qmv8(const QmvP& p0)
{
    extern __shared__ float4 smem4[];
    __shared__ float red[33];
    __shared__ float part[8][R][4];
    constexpr int G = SPLIT > 1 ? 1 : 32 / LANES;
    constexpr int RGB = SPLIT > 1 ? 8 / SPLIT : 8 * G;
    constexpr bool DX = MODE == M_DIRECT || MODE == M_INJECT_D || MODE == M_ADDE || MODE == M_PRE;
    QmvP p = p0;
    float* xs = reinterpret_cast<float*>(smem4);      // [R][K]
    float* xsum = xs + R * p.K;                         // [R][K / 16]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rgl = SPLIT > 1 ? warp / SPLIT : warp * G + lane / LANES;
    const int rg = blockIdx.x * RGB + rgl;
    const int c0 = SPLIT > 1 ? (warp % SPLIT) * 32 + lane : lane % LANES;
    const int cs = SPLIT > 1 ? 32 * SPLIT : LANES;
    const int nrg = p.N / 4;
    const bool valid = rg < nrg;
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        rows[r] = MODE == M_HUP ? rg + r * nrg : rg * 4 + r;
    float acc[R][4];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[q][r] = 0.0f;
    PDL_START();
    if (!DX)
    {
#pragma unroll
        for (int q = 0; q < R; ++q)
            qmv_stage<MODE>(p, q, xs + q * p.K, xsum + q * (p.K / 16), red);
    }
    if (valid)
    {
        const int KG = p.K / 128;
        const int nc = p.K / 16;
        for (int c = c0; c < nc; c += cs)
        {
            uint4 wv[4], wh[W16 ? 4 : 1];
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                if (W16)
                {
                    const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.w) + (size_t)rows[r] * p.K) + 2 * c;
                    wv[r] = __ldg(src);
                    wh[W16 ? r : 0] = __ldg(src + 1);
                }
                else
                    wv[r] = __ldg(reinterpret_cast<const uint4*>(p.w + (size_t)rows[r] * p.K) + c);
            }
            const int g = c >> 3;
            float sc[4], bb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                sc[r] = W16 ? 1.0f : __half2float(p.s[(size_t)rows[r] * KG + g]);
                bb[r] = W16 ? 0.0f : __half2float(p.b[(size_t)rows[r] * KG + g]);
            }
#pragma unroll
            for (int q = 0; q < R; ++q)
            {
                float xv[16];
                float xg;
                if (DX)
                {
                    const half* xq = p.x + (size_t)q * p.xrs;
                    uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xq + c * 16));
                    uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xq + c * 16 + 8));
                    const half2* h0 = reinterpret_cast<const half2*>(&x0);
                    const half2* h1 = reinterpret_cast<const half2*>(&x1);
                    xg = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float2 a = __half22float2(h0[j]), b = __half22float2(h1[j]);
                        xv[2 * j] = a.x;
                        xv[2 * j + 1] = a.y;
                        xv[8 + 2 * j] = b.x;
                        xv[8 + 2 * j + 1] = b.y;
                        if (MODE != M_PRE)
                            xg += (a.x + a.y) + (b.x + b.y);
                    }
                    if (MODE == M_PRE)
                        xg = p.xf[(size_t)q * (p.K / 16) + c];
                }
                else
                {
                    const float* xsq = xs + q * p.K;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float4 f = *reinterpret_cast<const float4*>(xsq + c * 16 + 4 * j);
                        xv[4 * j] = f.x;
                        xv[4 * j + 1] = f.y;
                        xv[4 * j + 2] = f.z;
                        xv[4 * j + 3] = f.w;
                    }
                    xg = xsum[q * (p.K / 16) + c];
                }
#pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const uint32_t* wd = reinterpret_cast<const uint32_t*>(&wv[r]);
                    float d = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi)
                    {
#pragma unroll
                        for (int b = 0; b < 4; ++b)
                            d = fmaf(W16 ? __half2float(reinterpret_cast<const half*>(wi < 2 ? &wv[r] : &wh[W16 ? r : 0])[(wi & 1) * 4 + b])
                                         : u8f(wd[wi], b),
                                xv[wi * 4 + b], d);
                    }
                    acc[q][r] += W16 ? d : sc[r] * d + bb[r] * xg;
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
#pragma unroll
            for (int o = LANES / 2; o > 0; o >>= 1)
                acc[q][r] += __shfl_xor_sync(0xffffffffu, acc[q][r], o);
        }
    if (SPLIT > 1)
    {
        if (lane == 0)
        {
#pragma unroll
            for (int q = 0; q < R; ++q)
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    part[warp][q][r] = acc[q][r];
        }
        __syncthreads();
        if (warp % SPLIT != 0)
            return;
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < SPLIT; ++j)
                    a += part[warp + j][q][r];
                acc[q][r] = a;
            }
    }
    const bool lead = SPLIT > 1 ? lane == 0 : (lane % LANES) == 0;
    if (MODE == M_HUP)
        qmv_hup_bi<R>(p);
    if (!lead || !valid)
        return;
    qmv_epi<MODE, R>(p, acc, rows, rg, nrg);
}

#define QMV8(name, MODE, LANES, SPLIT, R)                                                                              \
    KERNEL void __launch_bounds__(256) name(QmvP p)                                                                    \
    {                                                                                                                  \
        qmv8<MODE, LANES, SPLIT, R>(p);                                                                                \
    }                                                                                                                  \
    KERNEL void __launch_bounds__(256) name##_h(QmvP p)                                                                \
    {                                                                                                                  \
        qmv8<MODE, LANES, SPLIT, R, true>(p);                                                                          \
    }
// FP16-weight variants only (`name_h`)
#define QMV8H(name, MODE, LANES, SPLIT, R)                                                                             \
    KERNEL void __launch_bounds__(256) name##_h(QmvP p)                                                                \
    {                                                                                                                  \
        qmv8<MODE, LANES, SPLIT, R, true>(p);                                                                          \
    }
#define QMV8HR(name, MODE, LANES, SPLIT)                                                                               \
    QMV8H(name, MODE, LANES, SPLIT, 1)                                                                                 \
    QMV8H(name##_r2, MODE, LANES, SPLIT, 2)                                                                            \
    QMV8H(name##_r3, MODE, LANES, SPLIT, 3)                                                                            \
    QMV8H(name##_r4, MODE, LANES, SPLIT, 4)                                                                            \
    QMV8H(name##_r8, MODE, LANES, SPLIT, 8)                                                                            \
    QMV8H(name##_r16, MODE, LANES, SPLIT, 16)
#define QMV8R(name, MODE, LANES, SPLIT)                                                                                \
    QMV8(name, MODE, LANES, SPLIT, 1)                                                                                  \
    QMV8(name##_r2, MODE, LANES, SPLIT, 2)                                                                             \
    QMV8(name##_r3, MODE, LANES, SPLIT, 3)                                                                             \
    QMV8(name##_r4, MODE, LANES, SPLIT, 4)                                                                             \
    QMV8(name##_r8, MODE, LANES, SPLIT, 8)                                                                             \
    QMV8(name##_r16, MODE, LANES, SPLIT, 16)
QMV8(qmv8_plain_l32_s1, M_PLAIN, 32, 1, 1)
QMV8(qmv8_plain_l32_s2, M_PLAIN, 32, 2, 1)
QMV8(qmv8_plain_l32_s4, M_PLAIN, 32, 4, 1)
QMV8(qmv8_plain_l32_s8, M_PLAIN, 32, 8, 1)
QMV8R(qmv8_direct_l32_s1, M_DIRECT, 32, 1)
QMV8R(qmv8_direct_l32_s2, M_DIRECT, 32, 2)
QMV8R(qmv8_direct_l32_s4, M_DIRECT, 32, 4)
QMV8R(qmv8_direct_l32_s8, M_DIRECT, 32, 8)
QMV8R(qmv8_injectd_l32_s2, M_INJECT_D, 32, 2)
QMV8(qmv8_inject_l32_s2, M_INJECT, 32, 2, 1)
QMV8R(qmv8_swiglu_l32_s1, M_SWIGLU, 32, 1)
QMV8R(qmv8_hup_l16_s1, M_HUP, 16, 1)
QMV8R(qmv8_dout_l32_s2, M_DOUT, 32, 2)
QMV8HR(qmv8_adde_l32_s2, M_ADDE, 32, 2)
QMV8R(qmv8_pre_l32_s2, M_PRE, 32, 2)

// ====================================================================================================== FP16 GEMV
// y[N] = W x, W fp16 [N][K] row-major, x fp16 [K]; rows >= sig: y = sigmoid(fp16(y)). 4 rows per group, SPLIT warps
// per group.
struct GemvP
{
    const half* w;
    const half* x;
    half* y;
    int K;
    int N;
    int sig; // rows >= sig get sigmoid(fp16(y)) (N or more: none)
    int xrs; // R > 1: input / output row strides (elements)
    int yrs;
};

template <int SPLIT, int R>
__device__ __forceinline__ void gemv16(const GemvP& p)
{
    extern __shared__ float4 smem4[];
    // R > 1: the input rows staged in shared memory (each weight load serves R rows). R = 1: each lane reads its 8
    // inputs from global memory along with its weights (no staging round trip and barrier before the weight loads:
    // the router / ba / kv / iqk GEMVs are latency-bound, 1-4 MB each)
    const half* xs = R == 1 ? p.x : reinterpret_cast<half*>(smem4); // [R][K]
    __shared__ float part[8][R][4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (R > 1)
    {
#pragma unroll
        for (int q = 0; q < R; ++q)
            for (int i = tid * 8; i < p.K; i += blockDim.x * 8)
                *reinterpret_cast<uint4*>(reinterpret_cast<half*>(smem4) + q * p.K + i)
                    = *reinterpret_cast<const uint4*>(p.x + (size_t)q * p.xrs + i);
        __syncthreads();
    }
    constexpr int RGB = 8 / SPLIT;
    const int rg = blockIdx.x * RGB + warp / SPLIT;
    const int c0 = (warp % SPLIT) * 32 + lane, cs = 32 * SPLIT;
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        rows[r] = min(rg * 4 + r, p.N - 1);
    float acc[R][4];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[q][r] = 0.0f;
    if (rg * 4 < p.N)
    {
        for (int c = c0; c < p.K / 8; c += cs)
        {
            uint4 wv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
                wv[r] = __ldg(reinterpret_cast<const uint4*>(p.w + (size_t)rows[r] * p.K) + c);
#pragma unroll
            for (int q = 0; q < R; ++q)
            {
                uint4 xv = *reinterpret_cast<const uint4*>(xs + q * p.K + c * 8);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const half2* wh = reinterpret_cast<const half2*>(&wv[r]);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float2 a = __half22float2(wh[j]), b = __half22float2(xh[j]);
                        acc[q][r] = fmaf(a.x, b.x, acc[q][r]);
                        acc[q][r] = fmaf(a.y, b.y, acc[q][r]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[q][r] = warp_sum(acc[q][r]);
    if (SPLIT > 1)
    {
        if (lane == 0)
        {
#pragma unroll
            for (int q = 0; q < R; ++q)
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    part[warp][q][r] = acc[q][r];
        }
        __syncthreads();
        if (warp % SPLIT != 0)
            return;
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < SPLIT; ++j)
                    a += part[warp + j][q][r];
                acc[q][r] = a;
            }
    }
    if (lane != 0)
        return;
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            int row = rg * 4 + r;
            if (row < p.N)
            {
                half v = __float2half(acc[q][r]);
                p.y[(size_t)q * p.yrs + row] = row >= p.sig ? hsig(v) : v;
            }
        }
}
#define GEMV16(name, SPLIT, R)                                                                                         \
    KERNEL void __launch_bounds__(256) name(GemvP p)                                                                   \
    {                                                                                                                  \
        PDL_START();                                                                                                   \
        gemv16<SPLIT, R>(p);                                                                                           \
    }
#define GEMV16R(name, SPLIT)                                                                                           \
    GEMV16(name, SPLIT, 1)                                                                                             \
    GEMV16(name##_r2, SPLIT, 2)                                                                                        \
    GEMV16(name##_r3, SPLIT, 3)                                                                                        \
    GEMV16(name##_r4, SPLIT, 4)                                                                                        \
    GEMV16(name##_r8, SPLIT, 8)
GEMV16R(gemv16_s8, 8)
GEMV16R(gemv16_s2, 2)
