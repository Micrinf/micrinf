// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// CUDA kernels of the Micrinf engine (decode). Every kernel takes one parameter struct by value; the structs are
// mirrored by #[repr(C)] structs in crates/engine/cuda/src/params.rs (pointers first, then 32-bit scalars), so keep
// both in sync. The computations follow the Metal kernels of crates/engine/metal (src/kernels/*.metal,
// kernels/*.metal; same fp16 rounding points where cheap), which reproduce Apple MLX's op sequence (MIT, see NOTICE);
// reduction orders differ (warp shuffles), so results are close to, not bit-identical with, the Metal engine.
// Portions derived from Apple MLX (sdpa_vector, hadamard, rms_norm, rope, affine quantize; via the Metal bodies)
// are under the MIT license, Copyright (c) 2023 Apple Inc. (full text in NOTICE).
#include "common.cuh"
#include "trellis.cuh"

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
// per-row side inputs); its arithmetic is exactly that of R = 1. With eidx (MTP experts) block y handles routed pair
// pair = blockIdx.y: expert eidx[pair] (weights offset by its index times ew bytes / es scale entries), input row
// pair / xdiv, output row pair (R = 1).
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
    const int* eidx;    // routed experts (null: none)
    long long ew;       // bytes of one expert's weights
    int es;             // scale / bias entries of one expert
    int xrs;            // input row stride (elements; DOUT: of xf, z rows use zrs)
    int yrs;            // output row stride (elements; INJECT / DOUT: bus rows)
    int xdiv;           // routed pair -> input row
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
    if (p.eidx != nullptr)
    {
        const int pair = blockIdx.y, e = p.eidx[pair];
        p.w += (size_t)e * p.ew;
        p.s += (size_t)e * p.es;
        p.b += (size_t)e * p.es;
        p.x += (size_t)(pair / p.xdiv) * p.xrs;
        p.y += (size_t)pair * p.yrs;
    }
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
QMV8(qmv8_inject_l32_s4, M_INJECT, 32, 4, 1)
QMV8R(qmv8_swiglu_l32_s1, M_SWIGLU, 32, 1)
QMV8(qmv8_swiglu_l16_s1, M_SWIGLU, 16, 1, 1)
QMV8R(qmv8_hup_l16_s1, M_HUP, 16, 1)
QMV8R(qmv8_dout_l32_s2, M_DOUT, 32, 2)
QMV8(qmv8_dout_l32_s4, M_DOUT, 32, 4, 1)
QMV8R(qmv8_adde_l32_s2, M_ADDE, 32, 2)
QMV8R(qmv8_pre_l32_s2, M_PRE, 32, 2)
#include "dense_tr.cuh"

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
GEMV16(gemv16_s1, 1, 1)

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

// Merged passes with drafts (engine_multi.rs): the rows of a pass are grouped by sequence (a group's rows are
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

// ====================================================================================================== attention
// q / k norm + partial RoPE (first 64 of 256 dims, rotate-half, theta = rb = log2(base)) + KV append at pos = prm[0];
// blocks 0..15: q heads -> q; 16, 17: kv heads -> cache rows (KQ > 0: INT8 with fp16 scales per KQ values);
// block 16 also appends the indexer key qk[512 ..] -> ik[pos & (IK_RING - 1)] (a ring). 64 threads per block.
struct AttnPrepP
{
    const half* qg;
    const half* kv;
    const half* qk;
    const half* qn;
    const half* kn;
    const int* prm;
    half* q;
    uint8_t* kc;
    uint8_t* vc;
    half* ik;
    float rb;
    float eps;
    int cap;
    // non-null (batched decode): the row's [kc, vc, ik, kg] pointers (replace kc / vc / ik)
    const unsigned long long* tab;
};

template <int HD, int KQ>
__device__ __forceinline__ void kv_put4(uint8_t* row, int l, const float* v)
{
    if constexpr (KQ == 0)
    {
        half* r = reinterpret_cast<half*>(row);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            r[4 * l + k] = __float2half(v[k]);
    }
    else
    {
        float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int m = 1; m < KQ / 4; m <<= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
        half s = __float2half(a / 127.0f);
        float sf = __half2float(s);
        char4 q = make_char4(0, 0, 0, 0);
        if (sf > 0.0f)
        {
            q.x = (signed char)fminf(fmaxf(rintf(v[0] / sf), -127.0f), 127.0f);
            q.y = (signed char)fminf(fmaxf(rintf(v[1] / sf), -127.0f), 127.0f);
            q.z = (signed char)fminf(fmaxf(rintf(v[2] / sf), -127.0f), 127.0f);
            q.w = (signed char)fminf(fmaxf(rintf(v[3] / sf), -127.0f), 127.0f);
        }
        *reinterpret_cast<char4*>(row + 4 * l) = q;
        if ((4 * l) % KQ == 0)
            reinterpret_cast<half*>(row + HD)[4 * l / KQ] = s;
    }
}

template <int KQ>
__device__ __forceinline__ void attn_prep(const AttnPrepP& p0)
{
    constexpr int HD = 256, RD = 64, NH = 16, NKV = 2, ID = 128, IH = 4;
    constexpr int ROW = kv_row_bytes<HD, KQ>();
    __shared__ float red[33];
    __shared__ float normed[HD];
    AttnPrepP p = p0;
    if (p.tab != nullptr)
    {
        p.kc = reinterpret_cast<uint8_t*>(p.tab[0]);
        p.vc = reinterpret_cast<uint8_t*>(p.tab[1]);
        p.ik = reinterpret_cast<half*>(p.tab[2]);
    }
    const int lid = threadIdx.x, hh = blockIdx.x;
    const int pos = p.prm[0];
    const bool isq = hh < NH;
    const int j = isq ? 0 : hh - NH;
    const half* xr = isq ? p.qg + hh * 2 * HD : p.kv + j * HD;
    const half* wr = isq ? p.qn : p.kn;
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        tx[i] = __half2float(xr[lid * 4 + i]);
        acc += tx[i] * tx[i];
    }
    acc = block_sum(acc, red);
    float inv = rsqrtf(acc / HD + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(wr[lid * 4 + i]))));
    __syncthreads();
    constexpr int HALF = RD / 2;
    float o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int d = lid * 4 + i;
        float r;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float fd = float(dd) / float(HALF);
            float inv_freq = exp2f(-fd * p.rb);
            float th = float(pos) * inv_freq;
            float cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            r = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            r = normed[d];
        o[i] = __half2float(__float2half(r));
    }
    if (isq)
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            p.q[hh * HD + lid * 4 + i] = __float2half(o[i]);
        return;
    }
    const size_t pr = kv_row(kv_pt(p.prm), pos);
    uint8_t* krow = p.kc + ((size_t)j * p.cap + pr) * ROW;
    uint8_t* vrow = p.vc + ((size_t)j * p.cap + pr) * ROW;
    kv_put4<HD, KQ>(krow, lid, o);
    float vv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        vv[i] = __half2float(p.kv[NKV * HD + j * HD + lid * 4 + i]);
    kv_put4<HD, KQ>(vrow, lid, vv);
    if (j == 0 && p.ik != nullptr)
    {
        for (int d = lid; d < ID; d += blockDim.x)
            p.ik[ik_row(pos) * ID + d] = p.qk[IH * ID + d]; // ring (IK_RING)
    }
}
KERNEL void __launch_bounds__(64) attn_prep_f16(AttnPrepP p)
{
    PDL_START();
    attn_prep<0>(p);
}
KERNEL void __launch_bounds__(64) attn_prep_q8(AttnPrepP p)
{
    PDL_START();
    attn_prep<32>(p);
}

// indexer query: 4 heads of 128 from qk[0 : 512], rms(q_layernorm), RoPE at pos = prm[0] -> iq. 4 blocks x 32.
struct IdxQP
{
    const half* qk;
    const half* w;
    const int* prm;
    half* iq;
    float rb;
    float eps;
};
__device__ __forceinline__ void idx_q_body(IdxQP p)
{
    PDL_START();
    constexpr int ID = 128, RD = 64, HALF = 32;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, h = blockIdx.x, pos = p.prm[0];
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        tx[i] = __half2float(p.qk[h * ID + lid * 4 + i]);
        acc += tx[i] * tx[i];
    }
    acc = warp_sum(acc);
    float inv = rsqrtf(acc / ID + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(p.w[lid * 4 + i]))));
    __syncwarp();
    for (int d = lid; d < ID; d += 32)
    {
        float r;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float inv_freq = exp2f(-(float(dd) / float(HALF)) * p.rb);
            float th = float(pos) * inv_freq, cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            r = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            r = normed[d];
        p.iq[h * ID + d] = __float2half(r);
    }
}
KERNEL void __launch_bounds__(32) idx_q(IdxQP p)
{
    idx_q_body(p);
}

// indexer group key of group g = prm[2]: mean of its 4 keys (ring rows of ik), rms(k_layernorm), RoPE at 4 g (precise
// math) -> kg[g]
struct IdxGroupP
{
    const half* ik;
    const half* w;
    const int* prm;
    half* kg;
    float theta;
    float eps;
    const unsigned long long* tab; // non-null: the row's [kc, vc, ik, kg] (replace ik / kg)
};
__device__ __forceinline__ void idx_group_key_body(IdxGroupP p)
{
    PDL_START();
    if (p.tab != nullptr)
    {
        p.ik = reinterpret_cast<const half*>(p.tab[2]);
        p.kg = reinterpret_cast<half*>(p.tab[3]);
    }
    constexpr int ID = 128, RD = 64, HALF = 32;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, g = p.prm[2];
    if (g < 0)
        return;
    const int* pt = kv_pt(p.prm);
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int d = lid * 4 + i;
        float t = 0.0f;
        for (int r = 0; r < 4; ++r)
            t = __half2float(p.ik[ik_row(g * 4 + r) * ID + d]) + t; // ring (IK_RING)
        tx[i] = __half2float(__float2half(t * 0.25f));
        acc += tx[i] * tx[i];
    }
    acc = warp_sum(acc);
    float inv = rsqrtf(acc / ID + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(p.w[lid * 4 + i]))));
    __syncwarp();
    for (int d = lid; d < ID; d += 32)
    {
        float r;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float e = float(2 * dd) / float(RD);
            float invf = 1.0f / powf(p.theta, e);
            float f = float(g * 4) * invf;
            float cs = cosf(f), sn = sinf(f);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            r = d < HALF ? x1 * cs - x2 * sn : x2 * cs + x1 * sn;
        }
        else
            r = normed[d];
        p.kg[kv_grp(pt, g) * ID + d] = __float2half(r);
    }
}
KERNEL void __launch_bounds__(32) idx_group_key(IdxGroupP p)
{
    idx_group_key_body(p);
}

// indexer scores of the ng = prm[3] complete groups: sc[g] = sum_h relu(iq[h] . kg[g]) / sqrt(128); one warp per group
struct IdxScoreP
{
    const half* iq;
    const half* kg;
    const int* prm;
    float* sc;
    float isq;
    const unsigned long long* tab; // non-null: the row's [kc, vc, ik, kg] (replaces kg)
};
__device__ __forceinline__ void idx_score_body(IdxScoreP p)
{
    PDL_START();
    if (p.tab != nullptr)
        p.kg = reinterpret_cast<const half*>(p.tab[3]);
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= p.prm[3])
        return;
    const size_t gp = kv_grp(kv_pt(p.prm), g);
    float kgv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        kgv[j] = __half2float(p.kg[gp * 128 + lane * 4 + j]);
    float tot = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            d += __half2float(p.iq[h * 128 + lane * 4 + j]) * kgv[j];
        d = warp_sum(d);
        tot = fmaxf(d, 0.0f) + tot;
    }
    if (lane == 0)
        p.sc[g] = tot / p.isq;
}
KERNEL void __launch_bounds__(256) idx_score(IdxScoreP p)
{
    idx_score_body(p);
}

// top KG = 512 groups of the ng = prm[3] scores (descending, ties to the lower index; radix select + bitonic sort of
// the winners), written as tokens toks[i 4 + r] = 4 g_i + r, then the tail tokens 4 ng .. T - 1 (T = prm[4]).
struct IdxTopkP
{
    const float* sc;
    const int* prm;
    int* toks;
};
__device__ __forceinline__ void idx_topk_body(IdxTopkP p)
{
    PDL_START();
    constexpr int KG = 512;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int sh_cnt, sh_prefix, sh_need;
    __shared__ unsigned int chunk_eq[1024];
    __shared__ unsigned long long sel[KG];
    const unsigned tid = threadIdx.x;
    const int ng = p.prm[3], T = p.prm[4];
    auto keyf = [&](int i) -> unsigned {
        unsigned b = __float_as_uint(p.sc[i]);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    };
    unsigned prefix = 0, pmask = 0, need = KG;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        if (tid < 256)
            hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < ng; i += 1024)
        {
            unsigned k = keyf(i);
            if ((k & pmask) == prefix)
                atomicAdd(&hist[(k >> shift) & 0xFF], 1u);
        }
        __syncthreads();
        if (tid == 0)
        {
            unsigned acc = 0;
            int bsel = 0;
            for (int bkt = 255; bkt >= 0; bkt--)
            {
                unsigned hb = hist[bkt];
                if (acc + hb >= need)
                {
                    bsel = bkt;
                    break;
                }
                acc += hb;
            }
            sh_prefix = prefix | (unsigned(bsel) << shift);
            sh_need = need - acc;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
        pmask |= 0xFFu << shift;
    }
    const int per = (ng + 1023) / 1024;
    const int i0 = tid * per, i1 = min(ng, i0 + per);
    unsigned neq = 0;
    for (int i = i0; i < i1; i++)
        neq += keyf(i) == prefix ? 1u : 0u;
    chunk_eq[tid] = neq;
    if (tid == 0)
        sh_cnt = 0;
    __syncthreads();
    unsigned before = 0;
    for (unsigned t = 0; t < tid; t++)
        before += chunk_eq[t];
    for (int i = i0; i < i1; i++)
    {
        unsigned k = keyf(i);
        bool take = k > prefix;
        if (k == prefix)
        {
            take = before < need;
            before++;
        }
        if (take)
        {
            unsigned slot = atomicAdd(&sh_cnt, 1u);
            sel[slot] = ((unsigned long long)k << 32) | (unsigned long long)(0xFFFFFFFFu - unsigned(i));
        }
    }
    __syncthreads();
    for (unsigned k = 2; k <= KG; k <<= 1)
    {
        for (unsigned j = k >> 1; j > 0; j >>= 1)
        {
            if (tid < KG / 2)
            {
                unsigned i = 2 * j * (tid / j) + (tid % j);
                unsigned q = i + j;
                unsigned long long a = sel[i], c = sel[q];
                bool desc = (i & k) == 0;
                if (desc ? (a < c) : (a > c))
                {
                    sel[i] = c;
                    sel[q] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid < KG)
    {
        unsigned gi = 0xFFFFFFFFu - unsigned(sel[tid] & 0xFFFFFFFFull);
        for (int r = 0; r < 4; r++)
            p.toks[tid * 4 + r] = int(gi * 4 + r);
    }
    if ((int)tid < T - ng * 4)
        p.toks[KG * 4 + tid] = ng * 4 + tid;
}
KERNEL void __launch_bounds__(1024) idx_topk(IdxTopkP p)
{
    idx_topk_body(p);
}

// one-query attention over the KV cache, split over SPLITS key ranges per head (flash decoding): N = prm[1] keys,
// key i at position i (or toks[i] when SPARSE). part[(h SPLITS + s)] = {max, sum, o[256] (unnormalized)}.
// Grid (16 heads, SPLITS), 256 threads (8 warps, lane = 8 dims).
constexpr int SDPA_SPLITS = 16;
struct SdpaP
{
    const half* q;
    const uint8_t* kc;
    const uint8_t* vc;
    const int* toks;
    const int* prm;
    float* part;
    float scale;
    int cap;
    const unsigned long long* tab; // non-null: the row's [kc, vc, ik, kg] (replace kc / vc)
};
template <int KQ>
__device__ __forceinline__ void kv_get8(const uint8_t* row, int d, float* out)
{
    if constexpr (KQ == 0)
    {
        uint4 v = *reinterpret_cast<const uint4*>(row + 2 * d);
        const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float2 f = __half22float2(h[k]);
            out[2 * k] = f.x;
            out[2 * k + 1] = f.y;
        }
    }
    else
    {
        uint2 raw = *reinterpret_cast<const uint2*>(row + d);
        half s = reinterpret_cast<const half*>(row + 256)[d / KQ];
        const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            out[k] = __half2float(__float2half(float(c[k]) * __half2float(s)));
    }
}
template <int KQ, bool SPARSE>
__device__ __forceinline__ void sdpa_part(const SdpaP& p)
{
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>();
    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][D];
    const int head = blockIdx.x, split = blockIdx.y, kvh = head / 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int N = p.prm[1];
    const int chunk = (N + SDPA_SPLITS - 1) / SDPA_SPLITS;
    const int k0 = split * chunk, k1 = min(N, k0 + chunk);
    float qv[8];
    {
        uint4 v = *reinterpret_cast<const uint4*>(p.q + head * D + lane * 8);
        const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float2 f = __half22float2(h[k]);
            qv[2 * k] = f.x * p.scale;
            qv[2 * k + 1] = f.y * p.scale;
        }
    }
    const uint8_t* kc = p.tab != nullptr ? reinterpret_cast<const uint8_t*>(p.tab[0]) : p.kc;
    const uint8_t* vc = p.tab != nullptr ? reinterpret_cast<const uint8_t*>(p.tab[1]) : p.vc;
    const uint8_t* kb = kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = vc + (size_t)kvh * p.cap * ROW;
    const int* pt = kv_pt(p.prm);
    float m = -INFINITY, l = 0.0f, o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = k0 + warp; i < k1; i += 8)
    {
        const size_t pos = kv_row(pt, SPARSE ? p.toks[i] : i);
        float kk[8], vv[8];
        kv_get8<KQ>(kb + pos * ROW, lane * 8, kk);
        kv_get8<KQ>(vb + pos * ROW, lane * 8, vv);
        float sc = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            sc = fmaf(qv[j], kk[j], sc);
        sc = warp_sum(sc);
        float nm = fmaxf(m, sc);
        float f = __expf(m - nm), e = __expf(sc - nm);
        m = nm;
        l = l * f + e;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            o[j] = o[j] * f + e * vv[j];
    }
    if (lane == 0)
    {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sm_o[warp][lane * 8 + j] = o[j];
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        M = fmaxf(M, sm_m[w]);
    float* out = p.part + ((size_t)head * SDPA_SPLITS + split) * (2 + D);
    const int d = threadIdx.x;
    float acc = 0.0f, L = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w)
    {
        float f = sm_m[w] == -INFINITY ? 0.0f : __expf(sm_m[w] - M);
        acc += sm_o[w][d] * f;
        L += sm_l[w] * f;
    }
    out[2 + d] = acc;
    if (d == 0)
    {
        out[0] = M;
        out[1] = L;
    }
}
KERNEL void __launch_bounds__(256) sdpa_part_f16(SdpaP p)
{
    PDL_START();
    sdpa_part<0, false>(p);
}
KERNEL void __launch_bounds__(256) sdpa_part_f16_sparse(SdpaP p)
{
    PDL_START();
    sdpa_part<0, true>(p);
}
KERNEL void __launch_bounds__(256) sdpa_part_q8(SdpaP p)
{
    PDL_START();
    sdpa_part<32, false>(p);
}
KERNEL void __launch_bounds__(256) sdpa_part_q8_sparse(SdpaP p)
{
    PDL_START();
    sdpa_part<32, true>(p);
}

// combine the splits of a head and apply the output gate: og[h, d] = fp16(o) * sigmoid(qg[h 512 + 256 + d])
struct SdpaCombP
{
    const float* part;
    const half* qg;
    half* og;
};
__device__ __forceinline__ void sdpa_combine_body(SdpaCombP p)
{
    PDL_START();
    constexpr int D = 256;
    const int head = blockIdx.x, d = threadIdx.x;
    const float* base = p.part + (size_t)head * SDPA_SPLITS * (2 + D);
    float M = -INFINITY;
    for (int s = 0; s < SDPA_SPLITS; ++s)
        M = fmaxf(M, base[s * (2 + D)]);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < SDPA_SPLITS; ++s)
    {
        float ms = base[s * (2 + D)];
        float f = ms == -INFINITY ? 0.0f : __expf(ms - M);
        L += base[s * (2 + D) + 1] * f;
        acc += base[s * (2 + D) + 2 + d] * f;
    }
    float o = L == 0.0f ? acc : acc / L;
    half ov = __float2half(o);
    p.og[head * D + d] = __hmul(ov, hsig(p.qg[head * 2 * D + D + d]));
}
KERNEL void __launch_bounds__(256) sdpa_combine(SdpaCombP p)
{
    sdpa_combine_body(p);
}

// batched decode, dense projections as GEMMs: the router GEMM's gate row through the sigmoid as gemv16 does
// (y[r ys + col] = hsig(y[r ys + col]), r = thread)
struct SigColP
{
    half* y;
    int ys;
    int col;
    int rows;
};
KERNEL void __launch_bounds__(32) sig_col(SigColP p)
{
    PDL_START();
    const int r = threadIdx.x;
    if (r < p.rows)
        p.y[(size_t)r * p.ys + p.col] = hsig(p.y[(size_t)r * p.ys + p.col]);
}

// batched decode: the 4-bit lm_head copy as fp16 (w = fp16(s q + b)) for the GEMM of large passes; one warp per group
struct Lm4DeqP
{
    const uint16_t* q4;
    const half* s4;
    const half* b4;
    half* out;
    int groups;
};
KERNEL void __launch_bounds__(256) lm4_deq_f16(Lm4DeqP p)
{
    PDL_START();
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= p.groups)
        return;
    const float s = __half2float(p.s4[g]), b = __half2float(p.b4[g]);
    const unsigned q = p.q4[(size_t)g * 32 + lane];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        p.out[(size_t)g * 128 + lane * 4 + i] = __float2half(s * float((q >> (4 * i)) & 15u) + b);
}

// ---- batched decode (engine_batch.rs): the attention kernels for the rows of different sequences in one launch, row r
// = the last grid dimension, each with its own parameters (prm + 8 r), table entry (tab + r ts: [kc, vc, ik, kg]) and
// scratch rows; a row uses the QSA selection iff it has more than 512 complete groups (prm[3] > 512), as the
// single-stream step. Per row exactly the single-row kernels.
constexpr int B_TOKS = 512 * 4 + 4; // ints of a row's selected tokens
struct AttnPrepBP
{
    AttnPrepP a;
    int ts;
};
template <int KQ>
__device__ __forceinline__ void attn_prep_b(const AttnPrepBP& pb)
{
    AttnPrepP a = pb.a;
    const int r = blockIdx.y;
    a.qg += (size_t)r * 8192;
    a.kv += (size_t)r * 1024;
    a.qk += (size_t)r * 640;
    a.prm += r * 8;
    a.q += (size_t)r * 4096;
    a.tab += (size_t)r * pb.ts;
    attn_prep<KQ>(a);
}
KERNEL void __launch_bounds__(64) attn_prep_b_f16(AttnPrepBP p)
{
    PDL_START();
    attn_prep_b<0>(p);
}
KERNEL void __launch_bounds__(64) attn_prep_b_q8(AttnPrepBP p)
{
    PDL_START();
    attn_prep_b<32>(p);
}
KERNEL void __launch_bounds__(32) idx_q_b(IdxQP p)
{
    PDL_START();
    const int r = blockIdx.y;
    p.prm += r * 8;
    if (p.prm[3] <= 512)
        return;
    p.qk += (size_t)r * 640;
    p.iq += (size_t)r * 512;
    idx_q_body(p);
}
struct IdxGroupBP
{
    IdxGroupP a;
    int ts;
};
KERNEL void __launch_bounds__(32) idx_group_key_b(IdxGroupBP pb)
{
    PDL_START();
    IdxGroupP p = pb.a;
    const int r = blockIdx.y;
    p.prm += r * 8;
    p.tab += (size_t)r * pb.ts;
    idx_group_key_body(p);
}
struct IdxScoreBP
{
    IdxScoreP a;
    int ts;
    int scs; // floats per row of sc
};
KERNEL void __launch_bounds__(256) idx_score_b(IdxScoreBP pb)
{
    PDL_START();
    IdxScoreP p = pb.a;
    const int r = blockIdx.y;
    p.prm += r * 8;
    if (p.prm[3] <= 512)
        return;
    p.iq += (size_t)r * 512;
    p.tab += (size_t)r * pb.ts;
    p.sc += (size_t)r * pb.scs;
    idx_score_body(p);
}
struct IdxTopkBP
{
    IdxTopkP a;
    int scs;
};
KERNEL void __launch_bounds__(1024) idx_topk_b(IdxTopkBP pb)
{
    PDL_START();
    IdxTopkP p = pb.a;
    const int r = blockIdx.y;
    p.prm += r * 8;
    if (p.prm[3] <= 512)
        return;
    p.sc += (size_t)r * pb.scs;
    p.toks += (size_t)r * B_TOKS;
    idx_topk_body(p);
}
struct SdpaBP
{
    SdpaP a;
    int ts;
};
template <int KQ>
__device__ __forceinline__ void sdpa_part_b(const SdpaBP& pb)
{
    SdpaP p = pb.a;
    const int r = blockIdx.z;
    p.prm += r * 8;
    p.q += (size_t)r * 4096;
    p.toks += (size_t)r * B_TOKS;
    p.part += (size_t)r * 16 * SDPA_SPLITS * (2 + 256);
    p.tab += (size_t)r * pb.ts;
    if (p.prm[3] > 512)
        sdpa_part<KQ, true>(p);
    else
        sdpa_part<KQ, false>(p);
}
KERNEL void __launch_bounds__(256) sdpa_part_b_f16(SdpaBP p)
{
    PDL_START();
    sdpa_part_b<0>(p);
}
KERNEL void __launch_bounds__(256) sdpa_part_b_q8(SdpaBP p)
{
    PDL_START();
    sdpa_part_b<32>(p);
}
KERNEL void __launch_bounds__(256) sdpa_combine_b(SdpaCombP p)
{
    PDL_START();
    const int r = blockIdx.y;
    p.part += (size_t)r * 16 * SDPA_SPLITS * (2 + 256);
    p.qg += (size_t)r * 8192;
    p.og += (size_t)r * 4096;
    sdpa_combine_body(p);
}

// ====================================================================================================== MoE
// router: softmax over 256 logits (float), top 8 (ties to the lower index), renormalised -> idx [8], w fp16 [8]
struct RouterP
{
    const half* logits;
    int* idx;
    half* w;
};
__device__ __forceinline__ void warp_argmax(float& v, int& i)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i))
        {
            v = v2;
            i = i2;
        }
    }
}
KERNEL void __launch_bounds__(256) router_topk(RouterP p0)
{
    PDL_START();
    RouterP p = p0; // block = input row (logits rows of 260)
    p.logits += blockIdx.x * 260;
    p.idx += blockIdx.x * 8;
    p.w += blockIdx.x * 8;
    __shared__ float red[33];
    __shared__ float cv[64];
    __shared__ int ci[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float l = __half2float(p.logits[tid]);
    float m = warp_max(l);
    if (lane == 0)
        red[warp] = m;
    __syncthreads();
    float mm = red[0];
    for (int i = 1; i < 8; ++i)
        mm = fmaxf(mm, red[i]);
    __syncthreads();
    float e = expf(l - mm);
    float s = block_sum(e, red);
    // two levels (the same entries in the same order as 8 rounds of a block argmax): each warp's top 8 by shuffles,
    // then warp 0 picks the top 8 of the 64 candidates
    float cur = e / s;
    for (int k = 0; k < 8; ++k)
    {
        float v = cur;
        int i = tid;
        warp_argmax(v, i);
        if (lane == 0)
        {
            cv[warp * 8 + k] = v;
            ci[warp * 8 + k] = i;
        }
        if (tid == i)
            cur = -1.0f;
    }
    __syncthreads();
    if (warp != 0)
        return;
    float c0 = cv[lane], c1 = cv[32 + lane];
    int i0 = ci[lane], i1 = ci[32 + lane];
    float topv[8];
    int topi[8];
    for (int k = 0; k < 8; ++k)
    {
        bool first = c0 > c1 || (c0 == c1 && i0 < i1);
        float v = first ? c0 : c1;
        int i = first ? i0 : i1;
        warp_argmax(v, i);
        topv[k] = v;
        topi[k] = i;
        if (i0 == i)
            c0 = -2.0f;
        if (i1 == i)
            c1 = -2.0f;
    }
    if (lane == 0)
    {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k)
            sum += topv[k];
        for (int k = 0; k < 8; ++k)
        {
            p.idx[k] = topi[k];
            p.w[k] = __float2half(topv[k] / sum);
        }
    }
}

// xr = H diag(sign) x / sqrt(2048) (the trellis input rotation of a layer), one block of 256 threads
struct HadP
{
    const half* x;
    const int8_t* sign;
    half* xr;
};
KERNEL void __launch_bounds__(256) had_in(HadP p0)
{
    PDL_START();
    HadP p = p0; // block = input row
    p.x += blockIdx.x * 2048;
    p.xr += blockIdx.x * 2048;
    __shared__ float scratch[2048];
    const int t = threadIdx.x;
    float v[8];
    uint4 packed = *reinterpret_cast<const uint4*>(p.x + t * 8);
    const half2* h2 = reinterpret_cast<const half2*>(&packed);
    uint2 sg = *reinterpret_cast<const uint2*>(p.sign + t * 8);
    const int8_t* s8 = reinterpret_cast<const int8_t*>(&sg);
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f = __half22float2(h2[i]);
        v[2 * i] = f.x * float(s8[2 * i]);
        v[2 * i + 1] = f.y * float(s8[2 * i + 1]);
    }
    tr::groupRotate<2048>(v, scratch, t);
    uint4 result;
    half2* r2 = reinterpret_cast<half2*>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r2[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    *reinterpret_cast<uint4*>(p.xr + t * 8) = result;
}

// Record layout of one expert (gate_up [1024][2048], down [2048][512]) per store format: byte offsets of
// gate_up values / scales and down values / scales (trellis: f32 row scales, then the int8 input signs).
struct RecLayout
{
    int64_t guv, gus, dnv, dns, end;
};
__device__ __forceinline__ RecLayout rec_layout(int f)
{
    if (tr::isTB(f))
    {
        // fmt2: gate_up words (1024 rows x 16 segments), f32 scales + signs, down words (2048 x 4), scales + signs
        const int64_t gw = tr::tbBits(tr::tbPartCode(f, false)) / 32, dw = tr::tbBits(tr::tbPartCode(f, true)) / 32;
        const int64_t gus = 1024 * 16 * gw * 4, dnv = gus + 1024 * 4 + 2048, dns = dnv + 2048 * 4 * dw * 4;
        return {0, gus, dnv, dns, dns + 2048 * 4 + 512};
    }
    switch (f)
    {
    case tr::kFP16: return {0, 4194304, 4194304, 6291456, 6291456};
    case tr::kINT8: return {0, 2097152, 2129920, 3178496, 3194880};
    case tr::kINT4: return {0, 1048576, 1179648, 1703936, 1769472};
    case tr::kTRELLIS: return {0, 1114112, 1120256, 1677312, 1686016};
    case tr::kTRELLIS3: return {0, 851968, 858112, 1284096, 1292800};
    case tr::kTRELLIS2: return {0, 589824, 595968, 890880, 899584};
    default: return {0, 1638400, 1644544, 2463744, 2472448}; // kTRELLIS6
    }
}

// routed experts, gate + up: gu[k][1024] (float) for the 8 selected experts of one token. Grid (32, 8): 32 rows per
// block, blockIdx.y = routed slot k. Trellis records read the rotated input xr, the others x.
struct ExpAP
{
    const uint64_t* rec; // per expert: device address of its record
    const int* fmt;      // per expert: store format
    const int* idx;      // [8] selected experts
    const half* x;
    const half* xr;
    float* gu;
    // Offload strategy (all null when every record is resident): per routed pair the record to read (a VRAM slot or
    // the pinned host record), the slot to fill while reading it (read-through admission, or 0), and CPU pairs (skipped)
    const uint64_t* src;
    const uint64_t* dst;
    const int* cpu;
};
// Read-through admission: copy rows [r0, r0 + n) of one projection (values, then per-row scales; trellis: FP32 row
// scales followed by the projection's column signs, copied by the first block) from the host record into the slot.
__device__ __forceinline__ void rt_copy(const uint8_t* src, uint8_t* dst, int64_t vbeg, int64_t sbeg, int64_t send, int r0, int n,
    int rows, bool trel, bool first)
{
    const int64_t vb = (sbeg - vbeg) / rows;
    const uint4* vs = reinterpret_cast<const uint4*>(src + vbeg + r0 * vb);
    uint4* vd = reinterpret_cast<uint4*>(dst + vbeg + r0 * vb);
    for (int64_t i = threadIdx.x; i < n * vb / 16; i += blockDim.x)
        vd[i] = vs[i];
    const int64_t sb = trel ? 4 : (send - sbeg) / rows;
    const uint32_t* ss = reinterpret_cast<const uint32_t*>(src + sbeg + r0 * sb);
    uint32_t* sd = reinterpret_cast<uint32_t*>(dst + sbeg + r0 * sb);
    for (int64_t i = threadIdx.x; i < n * sb / 4; i += blockDim.x)
        sd[i] = ss[i];
    if (trel && first)
    {
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(src + sbeg + rows * 4);
        uint32_t* gd = reinterpret_cast<uint32_t*>(dst + sbeg + rows * 4);
        for (int64_t i = threadIdx.x; i < (send - sbeg - rows * 4) / 4; i += blockDim.x)
            gd[i] = gs[i];
    }
}
// Pairs of a multi-row pass (8 per row) that chose the same trellis expert are decoded once: the block of the
// first such pair handles all of them (at most one per row, <= 4), the others exit. Returns the pair count (0: not
// the first).
__device__ __forceinline__ int exp_owner(const int* idx, int k, int np, int e, int (&list)[4])
{
    for (int q = 0; q < k; ++q)
        if (idx[q] == e)
            return 0;
    int n = 0;
    for (int q = k; q < np && n < 4; ++q)
        if (idx[q] == e)
            list[n++] = q;
    return n;
}
constexpr int GU_PSTR = 1040; // half2 per staged gate_up activation (trellisPairPad layout)
constexpr int DN_PSTR = 264;  // half2 per staged down activation
// fmt2 part of rate code c (bits per segment tbBits(c)); 3INST parts (inst: codes <= c_inst3_max) or mul1
template <int NR, int SEG>
__device__ __forceinline__ void exp_rows_tb(int c, bool inst, const uint8_t* v, const float* s, int row0, const half2* x,
    int xstr, int lane, float (&acc)[NR][4])
{
    if (inst)
    {
        switch (c)
        {
        case 0: tr::trellisRowsDotTBFixed<192, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 1: tr::trellisRowsDotTBFixed<256, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 2: tr::trellisRowsDotTBFixed<320, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 3: tr::trellisRowsDotTBFixed<384, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 4: tr::trellisRowsDotTBFixed<448, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 5: tr::trellisRowsDotTBFixed<512, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 6: tr::trellisRowsDotTBFixed<640, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 7: tr::trellisRowsDotTBFixed<768, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 8: tr::trellisRowsDotTBFixed<896, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        default: tr::trellisRowsDotTBFixed<1024, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        }
        return;
    }
    switch (c)
    {
    case 0: tr::trellisRowsDotTBFixed<192, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 1: tr::trellisRowsDotTBFixed<256, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 2: tr::trellisRowsDotTBFixed<320, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 3: tr::trellisRowsDotTBFixed<384, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 4: tr::trellisRowsDotTBFixed<448, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 5: tr::trellisRowsDotTBFixed<512, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 6: tr::trellisRowsDotTBFixed<640, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 7: tr::trellisRowsDotTBFixed<768, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 8: tr::trellisRowsDotTBFixed<896, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    default: tr::trellisRowsDotTBFixed<1024, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    }
}
template <int NR, int SEG, int ROWS>
__device__ __forceinline__ void exp_rows(int f, const uint8_t* v, const void* sc, int row0, const void* xs, int xstr, int cols,
    int lane, const int (&list)[4], float* outf, half* outh)
{
    float acc[NR][4] = {};
    // f: the part format (tr::partFormat)
    if (tr::isTB(f))
        exp_rows_tb<NR, SEG>(tr::tbCode(f), tr::isInstPart(f), v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else if (f == tr::kTRELLIS)
        tr::trellisRowsDotFixed<SEG, NR>(v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else if (f == tr::kTRELLIS6)
        tr::trellisRowsDotKFixed<6, SEG, NR>(v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else if (f == tr::kTRELLIS3)
        tr::trellisRowsDotKFixed<3, SEG, NR>(v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else if (f == tr::kTRELLIS2)
        tr::trellisRowsDotKFixed<2, SEG, NR>(v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else
    {
        // plain formats are bandwidth-bound: the rows one after another (the weights come from L1 / L2 again)
#pragma unroll 1
        for (int n = 0; n < NR; ++n)
        {
            float a1[1][4] = {};
            const float* x = reinterpret_cast<const float*>(xs) + n * xstr;
            if (f == tr::kINT8)
                tr::rowsDot<tr::kINT8>(v, reinterpret_cast<const half*>(sc), row0, cols, x, 0, lane, a1);
            else if (f == tr::kINT4)
                tr::rowsDot<tr::kINT4>(v, reinterpret_cast<const half*>(sc), row0, cols, x, 0, lane, a1);
            else
                tr::rowsDot<tr::kFP16>(v, nullptr, row0, cols, x, 0, lane, a1);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[n][r] = a1[0][r];
        }
    }
    if (lane < 4)
    {
#pragma unroll
        for (int n = 0; n < NR; ++n)
        {
            float x = acc[n][0];
#pragma unroll
            for (int r = 1; r < 4; ++r)
                x = lane == r ? acc[n][r] : x;
            if (outf != nullptr)
                outf[list[n] * ROWS + row0 + lane] = x;
            else
                outh[list[n] * ROWS + row0 + lane] = __float2half(x);
        }
    }
}

template <int MR>
__device__ __forceinline__ void exp_gate_up_t(const ExpAP& p)
{
    PDL_START();
    __shared__ float4 sm4[MR * 2048 / 4];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
    const RecLayout L = rec_layout(f);
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * 32 + warp * 4;
    int list[4] = {k, 0, 0, 0};
    const int nr = MR == 1 ? 1 : exp_owner(p.idx, k, gridDim.y, e, list);
    if (nr == 0)
        return;
    if (p.dst != nullptr && p.dst[k] != 0)
    {
        uint8_t* d = reinterpret_cast<uint8_t*>(p.dst[k]);
        rt_copy(base, d, L.guv, L.gus, L.dnv, blockIdx.x * 32, 32, 1024, trel, blockIdx.x == 0);
        __syncthreads();
        base = d;
    }
    int xstr;
    if (trel)
    {
        half2* pairs = reinterpret_cast<half2*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int q = tid; q < 1024; q += 256)
                pairs[n * GU_PSTR + tr::trellisPairPad(q)] = reinterpret_cast<const half2*>(p.xr + (list[n] >> 3) * 2048)[q];
        xstr = GU_PSTR;
    }
    else
    {
        float* act = reinterpret_cast<float*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int i = tid; i < 2048; i += 256)
                act[n * 2048 + i] = __half2float(p.x[(list[n] >> 3) * 2048 + i]);
        xstr = 2048;
    }
    __syncthreads();
    const uint8_t* v = base + L.guv;
    const void* sc = base + L.gus;
    if (nr == 1)
        exp_rows<1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 2 && nr == 2)
        exp_rows<MR >= 2 ? 2 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 3 && nr == 3)
        exp_rows<MR >= 3 ? 3 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 4)
        exp_rows<MR >= 4 ? 4 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
}
// MR > 1 (one block per distinct expert of a multi-row pass, decoding it once for all its rows) is slower on Thor
// than one block per (row, expert) pair: the multi-row variants need ~100 registers (occupancy), and consecutive
// tokens share few experts. Verify passes use MR = 1 over 8 R pairs.
KERNEL void __launch_bounds__(256) exp_gate_up(ExpAP p)
{
    exp_gate_up_t<1>(p);
}

// routed experts, activation: a[k][i] = silu(g) u (fp16 roundings as the Metal kExpA epilogue); trellis records
// rotate it (input signs of the down projection, 512-point Hadamard, orthonormal). One block per routed slot.
struct ExpActP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* gu;
    float* act;
    const uint64_t* src;
    const int* cpu;
};
KERNEL void __launch_bounds__(256) exp_act(ExpActP p)
{
    PDL_START();
    __shared__ float a[512];
    const int k = blockIdx.x, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
    const int8_t* sign = reinterpret_cast<const int8_t*>(base + rec_layout(f).dns + 4 * 2048);
    for (int i = tid; i < 512; i += 256)
    {
        half g = __float2half(p.gu[k * 1024 + i]), u = __float2half(p.gu[k * 1024 + 512 + i]);
        half sgm = __float2half(1.0f / (1.0f + expf(-__half2float(g))));
        half sl = __float2half(__half2float(g) * __half2float(sgm));
        float h = __half2float(__float2half(__half2float(sl) * __half2float(u)));
        a[i] = trel ? h * float(sign[i]) : h;
    }
    __syncthreads();
    if (trel)
    {
        for (int hs = 1; hs < 512; hs <<= 1)
        {
            int i = (tid / hs) * 2 * hs + tid % hs;
            float x0 = a[i], x1 = a[i + hs];
            a[i] = x0 + x1;
            a[i + hs] = x0 - x1;
            __syncthreads();
        }
    }
    const float nrm = trel ? rsqrtf(512.0f) : 1.0f;
    for (int i = tid; i < 512; i += 256)
        p.act[k * 512 + i] = a[i] * nrm;
}

// routed experts, down: y[k][2048] = W_down act[k] (exp_act's output). Grid (64, 8), 32 rows per block.
struct ExpBP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* act;
    half* y;
    const uint64_t* src;
    const uint64_t* dst;
    const int* cpu;
};
template <int MR>
__device__ __forceinline__ void exp_down_t(const ExpBP& p)
{
    PDL_START();
    __shared__ float4 sm4[MR * 512 / 4 + 16];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
    const RecLayout L = rec_layout(f);
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * 32 + warp * 4;
    int list[4] = {k, 0, 0, 0};
    const int nr = MR == 1 ? 1 : exp_owner(p.idx, k, gridDim.y, e, list);
    if (nr == 0)
        return;
    if (p.dst != nullptr && p.dst[k] != 0)
    {
        uint8_t* d = reinterpret_cast<uint8_t*>(p.dst[k]);
        rt_copy(base, d, L.dnv, L.dns, L.end, blockIdx.x * 32, 32, 2048, trel, blockIdx.x == 0);
        __syncthreads();
        base = d;
    }
    int xstr;
    if (trel)
    {
        half2* pairs = reinterpret_cast<half2*>(sm4);
        for (int n = 0; n < nr; ++n)
            pairs[n * DN_PSTR + tr::trellisPairPad(tid)]
                = __floats2half2_rn(p.act[list[n] * 512 + 2 * tid], p.act[list[n] * 512 + 2 * tid + 1]);
        xstr = DN_PSTR;
    }
    else
    {
        float* a = reinterpret_cast<float*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int i = tid; i < 512; i += 256)
                a[n * 512 + i] = p.act[list[n] * 512 + i];
        xstr = 512;
    }
    __syncthreads();
    const uint8_t* v = base + L.dnv;
    const void* sc = base + L.dns;
    if (nr == 1)
        exp_rows<1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 2 && nr == 2)
        exp_rows<MR >= 2 ? 2 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 3 && nr == 3)
        exp_rows<MR >= 3 ? 3 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 4)
        exp_rows<MR >= 4 ? 4 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
}
KERNEL void __launch_bounds__(256) exp_down(ExpBP p)
{
    exp_down_t<1>(p);
}

// The codebook value of every 16-bit state (tests): out[s] = mul1, or 3INST when inst.
struct TbCodebookP
{
    half* out;
    int inst;
    int code; // inst: the rate code whose constants (c_inst3) are used
};
KERNEL void __launch_bounds__(256) tb_codebook(TbCodebookP p)
{
    const uint32_t s = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (s >= 65536)
        return;
    reinterpret_cast<half2*>(p.out)[s / 2] = p.inst ? tr::instPairK(s, s + 1, c_inst3[p.code % tr::kTB_CODES]) : tr::mul1Pair(s, s + 1);
}

// end of the MoE block: acc = sum_k fp16(y[k] w[k]) (fp16, k order), z = acc + fp16(sg sh), hx[s H + r] += fp16(z inj[s])
struct CombineP
{
    const half* y;
    const half* w;
    const half* sh;
    const half* sg;
    const half* inj;
    half* hx;
    // Offload: CPU-computed pairs (rows of cpuOut, host-mapped) and the CPU job counters (wait until done >= expected)
    const int* cpu;
    const half* cpuOut;
    const int* done;
    const int* expected;
};
KERNEL void __launch_bounds__(256) moe_combine(CombineP p0)
{
    PDL_START();
    CombineP p = p0; // blockIdx.y = row
    {
        const int q = blockIdx.y;
        p.y += q * 8 * 2048;
        p.w += q * 8;
        p.sh += q * 2048;
        p.sg += q * 260;
        p.inj += q * 4;
        p.hx += q * 4 * 2048;
    }
    __shared__ int oncpu[8];
    if (p.cpu != nullptr)
    {
        const int q = blockIdx.y;
        if (threadIdx.x < 8)
            oncpu[threadIdx.x] = p.cpu[q * 8 + threadIdx.x];
        __syncthreads();
        bool any = false;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            any |= oncpu[k] != 0;
        if (any && threadIdx.x == 0)
        {
            const int target = *reinterpret_cast<const volatile int*>(p.expected);
            while (*reinterpret_cast<const volatile int*>(p.done) < target)
                __nanosleep(256);
            __threadfence_system();
        }
        __syncthreads();
    }
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= 2048)
        return;
    half acc = __float2half(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        half yv = p.y[k * 2048 + r];
        if (p.cpu != nullptr && oncpu[k] != 0)
            yv = __ushort_as_half(reinterpret_cast<const volatile unsigned short*>(p.cpuOut)[(size_t)(blockIdx.y * 8 + k) * 2048 + r]);
        half pr = __hmul(yv, p.w[k]);
        acc = __hadd(pr, acc);
    }
    half ps = __hmul(p.sg[0], p.sh[r]);
    half z = __hadd(acc, ps);
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        half pr = __hmul(z, p.inj[s]);
        p.hx[s * 2048 + r] = __hadd(p.hx[s * 2048 + r], pr);
    }
}

// ====================================================================================================== lm_head
// stage 1: approximate logits from the 4-bit copy (MLX affine 4-bit g128: w u32 [N][256], s / b fp16 [N][16]), x fp16
// [2048]. 4 rows per warp, 32 rows per block; fp16 pair accumulation over 8 values, float across.
struct Qmv4P
{
    const uint32_t* w;
    const half* s;
    const half* b;
    const half* x;
    half* y;
    int N;
};
template <int R>
__device__ __forceinline__ void qmv4_lm_r(const Qmv4P& p)
{
    PDL_START();
    constexpr int K = 2048;
    __shared__ half2 xp[R][K / 2];
    __shared__ float xsum[R][K / 32]; // sums of the 32-value chunks
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // pairs (x[8j + i], x[8j + i + 4]) for word j, i < 4
#pragma unroll
    for (int m = 0; m < R; ++m)
    {
        const half* x = p.x + m * K;
        for (int q = tid; q < K / 2; q += 256)
        {
            int j = q >> 2, i = q & 3;
            xp[m][q] = __halves2half2(x[8 * j + i], x[8 * j + i + 4]);
        }
        if (tid < K / 32)
        {
            float s = 0.0f;
            for (int i = 0; i < 32; ++i)
                s += __half2float(x[tid * 32 + i]);
            xsum[m][tid] = s;
        }
    }
    __syncthreads();
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= p.N)
        return;
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        rows[r] = min(row0 + r, p.N - 1);
    float acc[R][4];
#pragma unroll
    for (int m = 0; m < R; ++m)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[m][r] = 0.0f;
    const half2 k1024 = __float2half2_rn(1024.0f);
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
    {
        const int c = lane + 32 * cc; // uint4 chunk = 32 values
        uint4 wv[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            wv[r] = __ldg(reinterpret_cast<const uint4*>(p.w + (size_t)rows[r] * (K / 8)) + c);
        const int g = c >> 2;
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            const uint32_t* wd = reinterpret_cast<const uint32_t*>(&wv[r]);
            const float sc = __half2float(p.s[(size_t)rows[r] * 16 + g]), bb = __half2float(p.b[(size_t)rows[r] * 16 + g]);
#pragma unroll
            for (int m = 0; m < R; ++m)
            {
                float d = 0.0f;
#pragma unroll
                for (int wi = 0; wi < 4; ++wi)
                {
                    half2 a2 = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        uint32_t bits = ((wd[wi] >> (4 * i)) & 0x000f000fu) | 0x64006400u;
                        half2 q = __hsub2(*reinterpret_cast<half2*>(&bits), k1024);
                        a2 = __hfma2(q, xp[m][(4 * c + wi) * 4 + i], a2);
                    }
                    float2 f = __half22float2(a2);
                    d += f.x + f.y;
                }
                acc[m][r] += sc * d + bb * xsum[m][c];
            }
        }
    }
#pragma unroll
    for (int m = 0; m < R; ++m)
    {
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[m][r] = warp_sum(acc[m][r]);
        if (lane < 4 && row0 + lane < p.N)
        {
            float v = acc[m][0];
#pragma unroll
            for (int r = 1; r < 4; ++r)
                v = lane == r ? acc[m][r] : v;
            p.y[(size_t)m * p.N + row0 + lane] = __float2half(v);
        }
    }
}
// R input rows (x rows of 2048, y rows of N)
KERNEL void __launch_bounds__(256) qmv4_lm(Qmv4P p)
{
    qmv4_lm_r<1>(p);
}
KERNEL void __launch_bounds__(256) qmv4_lm_r2(Qmv4P p)
{
    qmv4_lm_r<2>(p);
}
KERNEL void __launch_bounds__(256) qmv4_lm_r3(Qmv4P p)
{
    qmv4_lm_r<3>(p);
}
KERNEL void __launch_bounds__(256) qmv4_lm_r4(Qmv4P p)
{
    qmv4_lm_r<4>(p);
}
KERNEL void __launch_bounds__(256) qmv4_lm_r8(Qmv4P p)
{
    qmv4_lm_r<8>(p);
}

// presence penalty, stage 1: per vocabulary block of 2048, the indices of the 64 largest penalized approximate logits
// (fp16 order key << 16 | 0xFFFF - i, 4-pass radix select). P = pen[0] (float bits); entry i penalized when bit i of
// pen[8 ...] is set (or i == pen[1 + e], e < row m: verify drafts). Script-switch penalty (micrinf-engine
// engine/script.rs): B = scr[0] (float bits); when B != 0 and row m < 8 has scr[1 + m] != 0, every entry i with bit i
// of the Latin bitmap scr[9 ...] set is penalized too: the shift is s = P (presence hit) + B (Latin), applied as
// fp16(float(x) - s), one constant per entry, so the candidate argument of the presence penalty holds unchanged.
// B == 0: exactly the presence-only kernel.
// Repetition guard words `gd` (micrinf-engine engine/penalty.rs and engine/repeat.rs; layout in GD_* below):
// - banned tokens: when gd[GD_BAN] != 0, entry i is banned iff bit i of the ban bitmap gd[GD_BITMAP ...] is set, or
//   i == gd[GD_ONCE] (the once token) and row m < 8 has gd[GD_ONCE_ROWS + m] != 0; a banned entry is ranked like a
//   disallowed one (key 0xFFFF - i, below every allowed entry) and set to -inf by pen_argmax.
// - DRY penalty: when gd[GD_DRY] != 0, row m < 8 has n = gd[GD_DRY_N + m] (<= 16) entries (vocabulary-A index, amount
//   f32 bits) at gd[GD_DRY_E + 32 m ...]; an entry's index is also shifted by its amount D: s = P + B + D.
// Ban and DRY off (or no entries): exactly the kernel without them. Grid (NB, R), 256 threads.
#define GD_BAN 0
#define GD_ONCE 1
#define GD_ONCE_ROWS 2
#define GD_DRY 10
#define GD_DRY_N 11
#define GD_DRY_E 19
#define GD_BITMAP 275
struct PenTopkP
{
    const half* approx;
    const uint32_t* pen;
    const uint32_t* scr;
    const uint32_t* gd;
    int* cand;
    int V;
    // batched rows: word strides of the rows' pen / scr / gd (0: one set of words, row m = verify row m)
    int prs;
    int srs;
    int grs;
};
KERNEL void __launch_bounds__(256) pen_topk(PenTopkP p)
{
    PDL_START();
    constexpr int BLOCK = 2048, TOPK = 64, TPG = 256, KPT = BLOCK / TPG;
    __shared__ unsigned hist[256];
    __shared__ unsigned sel[2];
    __shared__ unsigned cnt;
    const int V = p.V, NB = (V + BLOCK - 1) / BLOCK;
    const unsigned tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const unsigned b = blockIdx.x, m = blockIdx.y;
    const half* ap = p.approx + (size_t)m * V;
    // batched rows (row strides != 0): row m's own words, read as row 0 of them
    const uint32_t* pen = p.pen + (size_t)m * p.prs;
    const uint32_t* scr = p.scr + (size_t)m * p.srs;
    const uint32_t* gd = p.gd + (size_t)m * p.grs;
    const unsigned mf = p.prs != 0 ? 0u : m;
    const float P = __uint_as_float(pen[0]);
    const float B = __uint_as_float(scr[0]);
    const bool SL = B != 0.0f && mf < 8u && scr[1 + mf] != 0u;
    const bool BN = gd[GD_BAN] != 0u;
    const unsigned BO = BN && mf < 8u && gd[GD_ONCE_ROWS + mf] != 0u ? gd[GD_ONCE] : 0xFFFFFFFFu;
    const unsigned DN = gd[GD_DRY] != 0u && mf < 8u ? min(gd[GD_DRY_N + mf], 16u) : 0u;
    const uint32_t* DL = gd + GD_DRY_E + 32 * mf;
    unsigned mine = 0; // the DRY entries in this thread's entries of the block
    for (unsigned e = 0; e < DN; ++e)
    {
        const unsigned di = DL[2 * e];
        if (di / BLOCK == b && (di % BLOCK) % TPG == tid)
            mine |= 1u << e;
    }
    unsigned key[KPT];
#pragma unroll
    for (int j = 0; j < KPT; ++j)
    {
        unsigned i = j * TPG + tid;
        unsigned gi = b * BLOCK + i;
        unsigned k = 0;
        if (gi < (unsigned)V && BN && ((((gd[GD_BITMAP + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u) || gi == BO))
            k = 0xFFFFu - i;
        else if (gi < (unsigned)V)
        {
            half x = ap[gi];
            float s = 0.0f;
            if (P != 0.0f)
            {
                bool hit = ((pen[8 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u;
                for (unsigned e = 0; e < mf; ++e)
                    hit = hit || pen[1 + e] == gi;
                if (hit)
                    s = P;
            }
            if (SL && ((scr[9 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u)
                s += B;
            for (unsigned q = mine; q != 0u; q &= q - 1u)
            {
                const unsigned e = __ffs(q) - 1;
                if (DL[2 * e] == gi)
                    s += __uint_as_float(DL[2 * e + 1]);
            }
            if (s != 0.0f)
                x = __float2half(__half2float(x) - s);
            unsigned short bits = __half_as_ushort(x);
            unsigned short ord = (bits & 0x8000) ? (unsigned short)(~bits) : (unsigned short)(bits | 0x8000);
            k = (unsigned(ord) << 16) | (0xFFFFu - i);
        }
        key[j] = k;
    }
    unsigned prefix = 0, mask = 0, kk = TOPK;
    for (int pass = 0; pass < 4; ++pass)
    {
        const unsigned shift = 24 - 8 * pass;
        hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < KPT; ++j)
            if ((key[j] & mask) == prefix)
                atomicAdd(&hist[(key[j] >> shift) & 255u], 1u);
        __syncthreads();
        if (sg == 0)
        {
            unsigned c[8], tot = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q)
            {
                c[q] = hist[255 - 8 * lane - q];
                tot += c[q];
            }
            unsigned incl = tot;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                unsigned t = __shfl_up_sync(0xffffffffu, incl, o);
                if ((int)lane >= o)
                    incl += t;
            }
            unsigned before = incl - tot;
            if (before < kk && kk <= before + tot)
            {
                unsigned acc = before;
                for (int q = 0; q < 8; ++q)
                {
                    if (acc + c[q] >= kk)
                    {
                        sel[0] = 255 - 8 * lane - q;
                        sel[1] = kk - acc;
                        break;
                    }
                    acc += c[q];
                }
            }
        }
        __syncthreads();
        prefix |= sel[0] << shift;
        mask |= 255u << shift;
        kk = sel[1];
        __syncthreads();
    }
    if (tid == 0)
        cnt = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < KPT; ++j)
    {
        if (key[j] >= prefix)
        {
            unsigned pos = atomicAdd(&cnt, 1u);
            unsigned li = 0xFFFFu - (key[j] & 0xFFFFu);
            if (pos < TOPK)
                p.cand[((size_t)m * NB + b) * TOPK + pos] = int(min(b * BLOCK + li, unsigned(V - 1)));
        }
    }
}

// stage 2: exact INT8 rows (MLX affine 8-bit g128 lm_head) of the M candidates written into the logits; one warp per
// candidate, 8 per block.
struct Q8RowsP
{
    const half* x;
    const uint8_t* w;
    const half* s;
    const half* b;
    const int* idx;
    half* logits;
    int M;
};
KERNEL void __launch_bounds__(256) q8_rows_scatter(Q8RowsP p)
{
    PDL_START();
    constexpr int K = 2048;
    __shared__ float xs[K];
    __shared__ float xsum[K / 16]; // sums of the 16-value chunks
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < K; i += 256)
        xs[i] = __half2float(p.x[i]);
    __syncthreads();
    if (tid < K / 16)
    {
        float s = 0.0f;
        for (int j = 0; j < 16; ++j)
            s += xs[tid * 16 + ((j + tid) & 15)];
        xsum[tid] = s;
    }
    __syncthreads();
    const int r = blockIdx.x * 8 + warp;
    if (r >= p.M)
        return;
    const int row = p.idx[r];
    float acc = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
    {
        const int c = lane + 32 * cc;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.w + (size_t)row * K) + c);
        const uint32_t* wd = reinterpret_cast<const uint32_t*>(&wv);
        float d = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 4; ++wi)
#pragma unroll
            for (int b = 0; b < 4; ++b)
                d = fmaf(u8f(wd[wi], b), xs[c * 16 + wi * 4 + b], d);
        const int g = c >> 3;
        acc += __half2float(p.s[(size_t)row * 16 + g]) * d + __half2float(p.b[(size_t)row * 16 + g]) * xsum[c];
    }
    acc = warp_sum(acc);
    if (lane == 0)
        p.logits[row] = __float2half(acc);
}

// q8_rows_scatter for FP16 rows (evaluation: the lm_head rescoring rows decoded from trellis at load)
KERNEL void __launch_bounds__(256) h_rows_scatter(Q8RowsP p)
{
    PDL_START();
    constexpr int K = 2048;
    __shared__ float xs[K];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < K; i += 256)
        xs[i] = __half2float(p.x[i]);
    __syncthreads();
    const int r = blockIdx.x * 8 + warp;
    if (r >= p.M)
        return;
    const int row = p.idx[r];
    const half* w = reinterpret_cast<const half*>(p.w) + (size_t)row * K;
    float acc = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 8; ++cc)
    {
        const int c = lane + 32 * cc;
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + c);
        const half* h = reinterpret_cast<const half*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(__half2float(h[j]), xs[c * 8 + j], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0)
        p.logits[row] = __float2half(acc);
}

// presence penalty on the final logits (in place) + greedy pick: out[2 m] = index, out[2 m + 1] = vmap[index]. The
// script-switch penalty (scr, see pen_topk) adds to the shift of the Latin entries of flagged rows:
// fp16(float(logit) - s). Banned entries (gd, see pen_topk) are set to -inf in place (the host's sampling never picks
// them either); the DRY entries of row m add their amounts to the shift. Grid (1, R), 1024 threads.
struct PenArgmaxP
{
    const int* vmap;
    const uint32_t* pen;
    const uint32_t* scr;
    const uint32_t* gd;
    half* logits;
    int* out;
    int V;
    int VP;
    int prs; // as PenTopkP
    int srs;
    int grs;
};
KERNEL void __launch_bounds__(1024) pen_argmax(PenArgmaxP p)
{
    PDL_START();
    __shared__ float bv[32];
    __shared__ int bix[32];
    const unsigned tid = threadIdx.x, lane = tid & 31, sg = tid >> 5, m = blockIdx.y;
    half* lg = p.logits + (size_t)m * p.VP;
    const uint32_t* pen = p.pen + (size_t)m * p.prs;
    const uint32_t* scr = p.scr + (size_t)m * p.srs;
    const uint32_t* gd = p.gd + (size_t)m * p.grs;
    const unsigned mf = p.prs != 0 ? 0u : m;
    const float P = __uint_as_float(pen[0]);
    const float B = __uint_as_float(scr[0]);
    const bool SL = B != 0.0f && mf < 8u && scr[1 + mf] != 0u;
    const bool BN = gd[GD_BAN] != 0u;
    const unsigned BO = BN && mf < 8u && gd[GD_ONCE_ROWS + mf] != 0u ? gd[GD_ONCE] : 0xFFFFFFFFu;
    const unsigned DN = gd[GD_DRY] != 0u && mf < 8u ? min(gd[GD_DRY_N + mf], 16u) : 0u;
    const uint32_t* DL = gd + GD_DRY_E + 32 * mf;
    unsigned mine = 0; // the DRY entries among this thread's indices
    for (unsigned e = 0; e < DN; ++e)
        if (DL[2 * e] % 1024u == tid)
            mine |= 1u << e;
    float v = -INFINITY;
    int ix = 0x7fffffff;
    for (int i = tid; i < p.V; i += 1024)
    {
        half c = lg[i];
        const unsigned gi = unsigned(i);
        if (BN && ((((gd[GD_BITMAP + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u) || gi == BO))
        {
            c = __float2half(-INFINITY);
            lg[i] = c;
        }
        else if (P != 0.0f || SL || mine != 0u)
        {
            float s = 0.0f;
            if (P != 0.0f)
            {
                bool hit = ((pen[8 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u;
                for (unsigned e = 0; e < mf; ++e)
                    hit = hit || pen[1 + e] == gi;
                if (hit)
                    s = P;
            }
            if (SL && ((scr[9 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u)
                s += B;
            for (unsigned q = mine; q != 0u; q &= q - 1u)
            {
                const unsigned e = __ffs(q) - 1;
                if (DL[2 * e] == gi)
                    s += __uint_as_float(DL[2 * e + 1]);
            }
            if (s != 0.0f)
            {
                c = __float2half(__half2float(c) - s);
                lg[i] = c;
            }
        }
        float cf = __half2float(c);
        if (cf > v || ix == 0x7fffffff)
        {
            v = cf;
            ix = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
        if (v2 > v || (v2 == v && i2 < ix))
        {
            v = v2;
            ix = i2;
        }
    }
    if (lane == 0)
    {
        bv[sg] = v;
        bix[sg] = ix;
    }
    __syncthreads();
    if (sg == 0)
    {
        v = bv[lane];
        ix = bix[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
            if (v2 > v || (v2 == v && i2 < ix))
            {
                v = v2;
                ix = i2;
            }
        }
        if (lane == 0)
        {
            p.out[2 * m] = ix;
            p.out[2 * m + 1] = p.vmap[ix];
        }
    }
}

// lm4 = MLX quantize(dequantize(lm_head 8-bit), 128, 4): one warp per group of 128 (lane = 4 values).
struct Lm4P
{
    const uint8_t* w8;
    const half* s8;
    const half* b8;
    uint16_t* q4;
    half* s4;
    half* b4;
    int groups;
};
KERNEL void __launch_bounds__(256) lm4_build(Lm4P p)
{
    PDL_START();
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= p.groups)
        return;
    const half s = p.s8[g], b = p.b8[g];
    float w[4];
    float wmin = 65504.0f, wmax = -65504.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        uint8_t d = p.w8[(size_t)g * 128 + lane * 4 + i];
        half t = __hmul(s, __float2half(float(d)));
        w[i] = __half2float(__hadd(t, b));
        wmin = fminf(wmin, w[i]);
        wmax = fmaxf(wmax, w[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    }
    const float n_bins = 15.0f, eps = 1e-7f;
    float scale = fmaxf((wmax - wmin) / n_bins, eps);
    bool side = fabsf(wmin) > fabsf(wmax);
    scale = side ? scale : -scale;
    float edge = side ? wmin : wmax;
    float q0 = roundf(edge / scale);
    bool at_zero = q0 == 0.0f;
    scale = at_zero ? scale : edge / q0;
    float bias = at_zero ? 0.0f : edge;
    if (lane == 0)
    {
        p.s4[g] = __float2half(scale);
        p.b4[g] = __float2half(bias);
    }
    unsigned q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = (unsigned)fminf(roundf((w[i] - bias) / scale), n_bins);
    p.q4[(size_t)g * 32 + lane] = (uint16_t)(q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12));
}

// ====================================================================================================== prefill
#include "prefill.cuh"
#include "offload.cuh"
#include "pages.cuh"

// ====================================================================================================== sampling
// logits of the lm_head candidates (after the penalty): vals[i] = logits[cand[i]] (f32), for sampling on the host
struct GatherP
{
    const int* cand;
    const half* logits;
    float* vals;
    int M;
};
KERNEL void __launch_bounds__(256) gather_logits(GatherP p)
{
    PDL_START();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.M)
        p.vals[i] = __half2float(p.logits[p.cand[i]]);
}
