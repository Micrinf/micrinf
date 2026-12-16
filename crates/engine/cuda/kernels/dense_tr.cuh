// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Dense (non-expert) tensors run directly from their trellis codes (fmt2_c8 version 4, codebook mul1; 3INST dense
// tensors are decoded to FP16 at load). A coded tensor of K columns and N rows
// holds, per row, K / 128 tail-biting segments of NB bits (512 .. 1024, NB / 32 words), one F32 scale per row and
// one I8 sign per column. Its weights are W[r] = signs . H (CB[states of row r] scale_r), H the unnormalized
// Sylvester Hadamard matrix of order K, so y_r = scale_r sum_j CB[state_rj] x'_j with the rotated input
// x' = H (signs . x) (H is symmetric). The kernels compute x' once per block (an orthonormal rotation, rounded to
// FP16: x'_j / sqrt(K), the factor goes back into the row scale) and then decode and dot the rows with the expert
// kernels' arithmetic (mul1Pair, one HFMA2 chain per 8 values, FP32 block sums).
//
//   qmvt<R>        the projection kernel of qmv8's modes (staging and epilogues shared with qmv8): rows4 words
//   tr_dec_f16     the tensor decoded to FP16 [N][K] in the original domain (the prefill's GEMMs: one tensor at a
//                  time into a scratch buffer; bit-identical with c8.rs decode_f16)
//   tr_rot_rows    rotation of n rows of the final hidden state (lm_head)
//   lm1t_r<R>      lm_head stage 1: the s1 tensor (rows4, 512 bits, K = 2048) against R rotated rows
//   lm2t_scatter   lm_head stage 2: rescoring rows of the rows1 tensor (c5 768 / c8 1024 ...) in FP32
#pragma once

// FWHT (unnormalized, f32) of K = 256 V values, thread t holding elements t V .. t V + V - 1 of a 256-thread block:
// spans < V in registers, V .. 16 V through shuffles, the rest across the 8 warps through `tmp` (K + 256 floats: rows padded by one to avoid bank conflicts). The
// butterflies run in the order of c8.rs fwht (a + b / a - b, ascending spans): bit-identical with it.
template <int V>
__device__ __forceinline__ void tr_fwht(float (&v)[V], float* tmp)
{
    const int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
#pragma unroll
    for (int len = 1; len < V; len <<= 1)
#pragma unroll
        for (int j = 0; j < V; ++j)
            if ((j & len) == 0)
            {
                const float a = v[j], b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
    {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < V; ++j)
        {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = up ? o - v[j] : v[j] + o;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < V; ++j)
        tmp[(sg * 32 + lane) * (V + 1) + j] = v[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < V; ++j)
    {
        float a[8];
#pragma unroll
        for (int s = 0; s < 8; ++s)
            a[s] = tmp[(s * 32 + lane) * (V + 1) + j];
#pragma unroll
        for (int len = 1; len < 8; len <<= 1)
#pragma unroll
            for (int s = 0; s < 8; ++s)
                if ((s & len) == 0)
                {
                    const float x = a[s], y = a[s + len];
                    a[s] = x + y;
                    a[s + len] = x - y;
                }
        float r = a[0];
#pragma unroll
        for (int s = 1; s < 8; ++s)
            r = sg == s ? a[s] : r;
        v[j] = r;
    }
}

// x' of the K staged values fx (f32, fp16-valued): x'_j = H (signs . fx) / sqrt(K) rounded to FP16, stored as the
// segment-padded pairs of tr_task (pair p at p + 4 (p / 64): 68 pairs per segment, 16-byte aligned for LDS.128). Every thread calls it; ends with a
// barrier (fx is free again).
template <int V>
__device__ __forceinline__ void tr_rotate_to(float* fx, const int8_t* sg, half* xhh, float inv)
{
    const int tid = threadIdx.x;
    float v[V];
#pragma unroll
    for (int j = 0; j < V; ++j)
        v[j] = fx[tid * V + j] * float(sg[tid * V + j]);
    tr_fwht<V>(v, fx);
#pragma unroll
    for (int j = 0; j < V; ++j)
    {
        const int e = tid * V + j, pr = e >> 1;
        xhh[2 * (pr + 4 * (pr >> 6)) + (e & 1)] = __float2half_rn(v[j] * inv);
    }
    __syncthreads();
}
__device__ __forceinline__ void tr_rotate_k(int K, float* fx, const int8_t* sg, half* xhh, float inv)
{
    switch (K)
    {
    case 256: tr_rotate_to<1>(fx, sg, xhh, inv); break;
    case 512: tr_rotate_to<2>(fx, sg, xhh, inv); break;
    case 1024: tr_rotate_to<4>(fx, sg, xhh, inv); break;
    case 2048: tr_rotate_to<8>(fx, sg, xhh, inv); break;
    case 4096: tr_rotate_to<16>(fx, sg, xhh, inv); break;
    default: tr_rotate_to<32>(fx, sg, xhh, inv); break; // 8192
    }
}

// The words of one half segment (64 values: states 64 h .. 64 h + 63) of a row: wp = word 0 of the row's segment in
// rows4 order (consecutive words `ws` apart). The windows start at word h NB / 64 and wrap modulo NB / 32 words
// (tail-biting).
template <int NB>
struct TrWords
{
    static constexpr int kNW = NB / 32;
    static constexpr int kHW = tr::tbPos<NB>(63) / 32 + 2;
    uint32_t w[kHW];
    __device__ __forceinline__ void load(const uint32_t* __restrict__ wp, size_t ws, int h)
    {
#pragma unroll
        for (int i = 0; i < kHW; ++i)
        {
            int wi = h * (NB / 64) + i;
            wi = wi >= kNW ? wi - kNW : wi;
            w[i] = __ldg(wp + (size_t) wi * ws);
        }
    }
};

// The half segment's words against R rotated inputs (x: the half's 32 pairs of input 0, pairs of input n at x + n qs).
// Accumulation as the experts': HFMA2 chains of 8 values (4 pairs) promoted to FP32 per chain.
template <int NB, int R>
__device__ __forceinline__ void tr_dot(const TrWords<NB>& t, const half2* __restrict__ x, int qs, float (&sum)[R])
{
#pragma unroll
    for (int n = 0; n < R; ++n)
        sum[n] = 0.0F;
#pragma unroll
    for (int q = 0; q < 8; ++q)
    {
        half2 a2[R];
#pragma unroll
        for (int n = 0; n < R; ++n)
            a2[n] = __float2half2_rn(0.0F);
        uint4 xv[R];
#pragma unroll
        for (int n = 0; n < R; ++n)
            xv[n] = *reinterpret_cast<const uint4*>(x + n * qs + 4 * q);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int b0 = tr::tbPos<NB>(8 * q + 2 * j);
            const int b1 = tr::tbPos<NB>(8 * q + 2 * j + 1);
            const uint32_t s0 = __funnelshift_r(t.w[b0 / 32], t.w[b0 / 32 + 1], b0 % 32) & 0xffffu;
            const uint32_t s1 = __funnelshift_r(t.w[b1 / 32], t.w[b1 / 32 + 1], b1 % 32) & 0xffffu;
            const half2 wv = tr::mul1Pair(s0, s1);
#pragma unroll
            for (int n = 0; n < R; ++n)
            {
                const uint32_t xw = j == 0 ? xv[n].x : j == 1 ? xv[n].y : j == 2 ? xv[n].z : xv[n].w;
                a2[n] = __hfma2(wv, *reinterpret_cast<const half2*>(&xw), a2[n]);
            }
        }
#pragma unroll
        for (int n = 0; n < R; ++n)
        {
            const float2 f = __half22float2(a2[n]);
            sum[n] += f.x + f.y;
        }
    }
}

// The tasks (row of the group, segment, half) of one 4-row group over its lanes c0, c0 + cs, ...: acc[n][r] gets the
// sums of the lane's tasks of row r (rows[r]).
template <int NB, int R>
__device__ __forceinline__ void tr_group(const uint32_t* words, int segs, const int (&rows)[4], int c0, int cs,
    const half2* xh, int qs, float (&acc)[R][4])
{
    constexpr int kNW = NB / 32;
    const int lsegs = 31 - __clz(segs), T = 8 * segs;
    auto addr = [&](int t, int& h, int& r, int& g) -> const uint32_t*
    {
        h = t >> (lsegs + 2);
        r = (t >> lsegs) & 3;
        g = t & (segs - 1);
        const int row = r == 0 ? rows[0] : r == 1 ? rows[1] : r == 2 ? rows[2] : rows[3];
        return words + ((size_t) (row >> 2) * kNW * 4 + (row & 3)) * segs + g;
    };
    for (int t = c0; t < T; t += cs)
    {
        int h, r, g;
        TrWords<NB> cur;
        cur.load(addr(t, h, r, g), (size_t) 4 * segs, h);
        float sum[R];
        tr_dot<NB, R>(cur, xh + g * 68 + 32 * h, qs, sum);
#pragma unroll
        for (int n = 0; n < R; ++n)
        {
            acc[n][0] += r == 0 ? sum[n] : 0.0F;
            acc[n][1] += r == 1 ? sum[n] : 0.0F;
            acc[n][2] += r == 2 ? sum[n] : 0.0F;
            acc[n][3] += r == 3 ? sum[n] : 0.0F;
        }
    }
}

template <int R>
__device__ __forceinline__ void tr_group_nb(int nb, const uint32_t* words, int segs, const int (&rows)[4], int c0,
    int cs, const half2* xh, int qs, float (&acc)[R][4])
{
    switch (nb)
    {
    case 512: tr_group<512, R>(words, segs, rows, c0, cs, xh, qs, acc); break;
    case 640: tr_group<640, R>(words, segs, rows, c0, cs, xh, qs, acc); break;
    case 768: tr_group<768, R>(words, segs, rows, c0, cs, xh, qs, acc); break;
    case 896: tr_group<896, R>(words, segs, rows, c0, cs, xh, qs, acc); break;
    default: tr_group<1024, R>(words, segs, rows, c0, cs, xh, qs, acc); break;
    }
}

// Dynamic shared memory of qmvt: the staged input row (K + 256 floats: rows padded by one to avoid bank conflicts) and R rotated rows of K / 2 + K / 128 pairs.
__host__ __device__ __forceinline__ constexpr int tr_smem(int K, int R)
{
    return 4 * (K + 256) + 4 * R * (K / 2 + K / 32);
}

// y = W x for trellis-coded W (rows4), R input rows, the MODE of the projection in p.tmode (input staging and
// epilogue as qmv8's). A block of 256 threads handles 256 / tlg groups of 4 rows, tlg lanes per group (tlg >= 64:
// whole warps share the group and add their sums through shared memory). Grid: ceil(N / 4 / (256 / tlg)).
template <int R>
__device__ __forceinline__ void qmvt(const QmvP& p)
{
    extern __shared__ float4 smem4[];
    __shared__ float part[8][R][4];
    __shared__ float red[1];
    const int K = p.K, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qs = K / 2 + K / 32, LG = p.tlg, mode = p.tmode;
    float* fx = reinterpret_cast<float*>(smem4);
    // (with the rotated rows precomputed the staging area is not needed: they sit at the start)
    half2* xh = p.xr != nullptr ? reinterpret_cast<half2*>(fx) : reinterpret_cast<half2*>(fx + K + 256);
    const int rgl = tid / LG, gpb = 256 / LG, nrg = p.N / 4, nblk = (nrg + gpb - 1) / gpb;
    const bool hup = mode == M_HUP;
    PDL_START();
    const float inv = 1.0F / sqrtf(float(K));
    if (p.xr != nullptr)
    {
        // the rotated rows were computed once for the pass (tr_prerot_pairs): copy them to shared memory
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.xr);
        uint32_t* dst = reinterpret_cast<uint32_t*>(xh);
        for (int i = tid; i < R * qs; i += 256)
            dst[i] = src[i];
        __syncthreads();
    }
    else
    {
#pragma unroll
    for (int q = 0; q < R; ++q)
    {
        switch (mode)
        {
        case M_SWIGLU: qmv_stage<M_SWIGLU, false>(p, q, fx, nullptr, red); break;
        case M_HUP: qmv_stage<M_HUP, false>(p, q, fx, nullptr, red); break;
        case M_DOUT: qmv_stage<M_DOUT, false>(p, q, fx, nullptr, red); break;
        default: qmv_stage<M_PLAIN, false>(p, q, fx, nullptr, red); break;
        }
        tr_rotate_k(K, fx, reinterpret_cast<const int8_t*>(p.b), reinterpret_cast<half*>(xh + (size_t) q * qs), inv);
    }
    }
    if (hup)
        qmv_hup_bi<R>(p);
    const float* sc = reinterpret_cast<const float*>(p.s);
    const float norm = sqrtf(float(K));
    const int split = LG >= 64 ? LG / 32 : 1;
    // the block's groups: block b, b + gridDim.x, ... (the rotation above is done once per block)
    for (int blk = blockIdx.x; blk < nblk; blk += gridDim.x)
    {
        const int rg = blk * gpb + rgl;
        const bool valid = rg < nrg;
        int rows[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            rows[r] = hup ? rg + r * nrg : rg * 4 + r;
        float acc[R][4];
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[q][r] = 0.0F;
        if (valid)
            tr_group_nb<R>(p.tn, reinterpret_cast<const uint32_t*>(p.w), K >> 7, rows, tid % LG, LG, xh, qs, acc);
#pragma unroll
        for (int q = 0; q < R; ++q)
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                    if (o < LG)
                        acc[q][r] += __shfl_xor_sync(0xffffffffu, acc[q][r], o);
            }
        bool lead = LG >= 32 ? lane == 0 : (lane % LG) == 0;
        if (split > 1)
        {
            __syncthreads();
            if (lane == 0)
            {
#pragma unroll
                for (int q = 0; q < R; ++q)
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        part[warp][q][r] = acc[q][r];
            }
            __syncthreads();
            if (warp % split != 0)
                lead = false;
            else
#pragma unroll
                for (int q = 0; q < R; ++q)
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        float a = 0.0F;
                        for (int j = 0; j < split; ++j)
                            a += part[warp + j][q][r];
                        acc[q][r] = a;
                    }
        }
        if (!lead || !valid)
            continue;
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            const float s = sc[rows[r]] * norm;
#pragma unroll
            for (int q = 0; q < R; ++q)
                acc[q][r] *= s;
        }
        switch (mode)
        {
        case M_SWIGLU:
        case M_PLAIN:
        case M_DIRECT: qmv_epi<M_PLAIN, R>(p, acc, rows, rg, nrg); break;
        case M_ADDE: qmv_epi<M_ADDE, R>(p, acc, rows, rg, nrg); break;
        case M_HUP: qmv_epi<M_HUP, R>(p, acc, rows, rg, nrg); break;
        default: qmv_epi<M_INJECT, R>(p, acc, rows, rg, nrg); break; // INJECT, INJECT_D, DOUT, PRE
        }
    }
}

#define QMVT(R)                                                                                                        \
    KERNEL void __launch_bounds__(256) qmvt_r##R(QmvP p)                                                               \
    {                                                                                                                  \
        qmvt<R>(p);                                                                                                    \
    }
QMVT(1)
QMVT(2)
QMVT(3)
QMVT(4)
QMVT(8)

// ------------------------------------------------------------------------------------------------ FP16 decode
struct TrDecP
{
    const uint32_t* w;
    const float* sc;
    const int8_t* sg;
    half* out;
    int K;
    int N;
    int tn;
    int rows1; // rows1 layout (row-contiguous words), else rows4
};

// The 16-bit state t of the segment of row `row` (words wp: word 0 of the segment, stride ws): the cyclic window at
// bit tbPos(t) of the NB-bit stream.
__device__ __forceinline__ uint32_t tr_state(const uint32_t* wp, size_t ws, int NB, int t)
{
    const int pos = ((t + 1) * NB) / 128 - NB / 128;
    const int nw = NB >> 5, w0 = pos >> 5;
    const uint32_t lo = __ldg(wp + (size_t) w0 * ws);
    const uint32_t hi = __ldg(wp + (size_t) (w0 + 1 == nw ? 0 : w0 + 1) * ws);
    return __funnelshift_r(lo, hi, pos & 31) & 0xffffu;
}
__device__ __forceinline__ float tr_cb(uint32_t s)
{
    return __half2float(tr::mul1Pair(s, s).x);
}

template <int V>
__device__ __forceinline__ void tr_dec_row(const TrDecP& p, int row, float* tmp)
{
    const int tid = threadIdx.x, segs = p.K >> 7, nw = p.tn >> 5;
    const float scale = p.sc[row];
    float v[V];
#pragma unroll
    for (int j = 0; j < V; ++j)
    {
        const int e = tid * V + j, g = e >> 7, t = e & 127;
        const uint32_t* wp;
        size_t ws;
        if (p.rows1)
        {
            wp = p.w + ((size_t) row * segs + g) * nw;
            ws = 1;
        }
        else
        {
            wp = p.w + ((size_t) (row >> 2) * nw * 4 + (row & 3)) * segs + g;
            ws = (size_t) 4 * segs;
        }
        v[j] = tr_cb(tr_state(wp, ws, p.tn, t)) * scale;
    }
    tr_fwht<V>(v, tmp);
#pragma unroll
    for (int j = 0; j < V; ++j)
    {
        const int e = tid * V + j;
        p.out[(size_t) row * p.K + e] = __float2half_rn(v[j] * float(p.sg[e]));
    }
}

// One block per row (256 threads, K = 256 .. 8192): row blockIdx.x of the tensor as FP16 in the original domain.
KERNEL void __launch_bounds__(256) tr_dec_f16(TrDecP p)
{
    extern __shared__ float4 smem4[];
    float* tmp = reinterpret_cast<float*>(smem4);
    switch (p.K)
    {
    case 256: tr_dec_row<1>(p, blockIdx.x, tmp); break;
    case 512: tr_dec_row<2>(p, blockIdx.x, tmp); break;
    case 1024: tr_dec_row<4>(p, blockIdx.x, tmp); break;
    case 2048: tr_dec_row<8>(p, blockIdx.x, tmp); break;
    case 4096: tr_dec_row<16>(p, blockIdx.x, tmp); break;
    default: tr_dec_row<32>(p, blockIdx.x, tmp); break;
    }
}

// ------------------------------------------------------------------------------------------------ lm_head
struct TrRotP
{
    const half* x; // rows of xrs
    const int8_t* sg;
    float* out;    // [n][2048] f32: H (signs . x) / sqrt(2048)
    int xrs;
};
// Grid (n), 256 threads: one row of the final hidden state rotated, f32.
KERNEL void __launch_bounds__(256) tr_rot_rows(TrRotP p)
{
    __shared__ float fx[2048 + 256];
    PDL_START();
    const int tid = threadIdx.x;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = __half2float(p.x[(size_t) blockIdx.x * p.xrs + tid * 8 + j]) * float(p.sg[tid * 8 + j]);
    tr_fwht<8>(v, fx);
    const float inv = 1.0F / sqrtf(2048.0F);
#pragma unroll
    for (int j = 0; j < 8; ++j)
        p.out[(size_t) blockIdx.x * 2048 + tid * 8 + j] = v[j] * inv;
}

struct Lm1tP
{
    const uint32_t* w; // s1 words (rows4, 512 bits, 16 segments per row)
    const float* sc;
    const float* xr;   // rotated rows [R][2048] f32
    half* y;           // logits rows of ldy
    int N;             // rows to compute
    int ldy;
};
// lm_head stage 1: the first N rows of the s1 tensor against R rotated rows; 8 warps, one 4-row group each.
template <int R>
__device__ __forceinline__ void lm1t(const Lm1tP& p)
{
    __shared__ __align__(16) half2 xh[R][68 * 16];
    PDL_START();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int q = 0; q < R; ++q)
        for (int e = tid; e < 2048; e += 256)
        {
            const int pr = e >> 1;
            reinterpret_cast<half*>(xh[q])[2 * (pr + 4 * (pr >> 6)) + (e & 1)] = __float2half_rn(p.xr[q * 2048 + e]);
        }
    __syncthreads();
    const int rg = blockIdx.x * 8 + warp;
    if (rg * 4 >= p.N)
        return;
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        rows[r] = rg * 4 + r;
    float acc[R][4];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[q][r] = 0.0F;
    tr_group<512, R>(p.w, 16, rows, lane, 32, &xh[0][0], 68 * 16, acc);
    const float norm = sqrtf(2048.0F);
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int r = 0; r < 4; ++r)
        {
            const float a = warp_sum(acc[q][r]);
            if (lane == 0 && rows[r] < p.N)
                p.y[(size_t) q * p.ldy + rows[r]] = __float2half(a * p.sc[rows[r]] * norm);
        }
}
#define LM1T(R)                                                                                                        \
    KERNEL void __launch_bounds__(256) lm1t_r##R(Lm1tP p)                                                              \
    {                                                                                                                  \
        lm1t<R>(p);                                                                                                    \
    }
LM1T(1)
LM1T(2)
LM1T(3)
LM1T(4)
LM1T(8)

struct Lm2tP
{
    const float* xr;   // the row's rotated hidden state [2048] f32
    const uint32_t* w; // rows1 words
    const float* sc;
    const int* idx;    // candidate rows
    half* logits;
    int M;
    int tn;
};
// lm_head stage 2: logits[idx[m]] = exact dot of the rotated hidden state with the decoded candidate row (f32).
// A warp per candidate: lane = (half, segment) of the 16 segments, 64 values each.
template <int NB>
__device__ __forceinline__ void lm2t(const Lm2tP& p, const float* xs)
{
    constexpr int kNW = NB / 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m = blockIdx.x * 8 + warp;
    if (m >= p.M)
        return;
    const int row = p.idx[m], g = lane & 15, h = lane >> 4;
    const uint32_t* wp = p.w + ((size_t) row * 16 + g) * kNW;
    float acc = 0.0F;
    const float* x = xs + g * 129 + 64 * h;
    for (int t = 0; t < 64; ++t)
    {
        const int pos = ((64 * h + t + 1) * NB) / 128 - NB / 128;
        const int w0 = pos >> 5;
        const uint32_t lo = __ldg(wp + w0), hi = __ldg(wp + (w0 + 1 == kNW ? 0 : w0 + 1));
        const uint32_t s = __funnelshift_r(lo, hi, pos & 31) & 0xffffu;
        acc = fmaf(tr_cb(s), x[t], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0)
        p.logits[row] = __float2half(acc * p.sc[row] * sqrtf(2048.0F));
}
KERNEL void __launch_bounds__(256) lm2t_scatter(Lm2tP p)
{
    __shared__ float xs[2048 + 16];
    PDL_START();
    for (int e = threadIdx.x; e < 2048; e += 256)
        xs[e + (e >> 7)] = p.xr[e];
    __syncthreads();
    switch (p.tn)
    {
    case 512: lm2t<512>(p, xs); break;
    case 640: lm2t<640>(p, xs); break;
    case 768: lm2t<768>(p, xs); break;
    case 896: lm2t<896>(p, xs); break;
    default: lm2t<1024>(p, xs); break;
    }
}

// The rotated input rows of qmvt (its pair layout, qs = K / 2 + K / 32 pairs per row) computed once per pass: grid
// (rows), row q staged as qmvt does (mode p.tmode) and rotated; written to p.xr + q qs pairs.
KERNEL void __launch_bounds__(256) tr_prerot_pairs(QmvP p)
{
    extern __shared__ float4 smem4[];
    __shared__ float red[1];
    float* fx = reinterpret_cast<float*>(smem4);
    const int K = p.K, q = blockIdx.x;
    PDL_START();
    switch (p.tmode)
    {
    case M_SWIGLU: qmv_stage<M_SWIGLU, false>(p, q, fx, nullptr, red); break;
    case M_HUP: qmv_stage<M_HUP, false>(p, q, fx, nullptr, red); break;
    case M_DOUT: qmv_stage<M_DOUT, false>(p, q, fx, nullptr, red); break;
    default: qmv_stage<M_PLAIN, false>(p, q, fx, nullptr, red); break;
    }
    const int qs = K / 2 + K / 32;
    tr_rotate_k(K, fx, reinterpret_cast<const int8_t*>(p.b), reinterpret_cast<half*>(p.xr) + (size_t) q * qs * 2,
        1.0F / sqrtf(float(K)));
}
