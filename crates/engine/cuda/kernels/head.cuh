// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The lm_head of a decode pass: the trellis-coded stage 1 / stage 2 kernels, the two-stage pick with the presence, script
// and ban penalties, the DRY penalty words, and the gather of candidate logits for sampling.
// Portions derived from Apple MLX (MIT license, Copyright (c) 2023 Apple Inc.; see NOTICE).
#pragma once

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
    const uint32_t* w; // s1 words (rows4, 384 or 512 bits, 16 segments per row)
    const float* sc;
    const float* xr;   // rotated rows [R][2048] f32
    half* y;           // logits rows of ldy
    int N;             // rows to compute
    int ldy;
    int tn;            // bits per segment of the s1 tensor: 384 or 512 (0 = 512)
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
    if (p.tn == 384)
        tr_group<384, R>(p.w, 16, rows, lane, 32, &xh[0][0], 68 * 16, acc);
    else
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
    case 384: lm2t<384>(p, xs); break;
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

// ====================================================================================================== lm_head
// presence penalty, stage 1: per vocabulary block of 2048, the indices of the 64 largest penalized approximate logits
// (fp16 order key << 16 | 0xFFFF - i, 4-pass radix select). P = pen[0] (float bits); entry i penalized when bit i of
// pen[8 ...] is set (or i == pen[1 + e], e < row m: verify drafts). Script-switch penalty (micrinf-engine
// engine/script.rs): B = scr[0] (float bits); when B != 0 and row m < 8 has scr[1 + m] != 0, every entry i with bit i
// of the Latin bitmap scr[20 ...] set is penalized too: the shift is s = P (presence hit) + B (Latin), applied as
// fp16(float(x) - s), one constant per entry, so the candidate argument of the presence penalty holds unchanged.
// B == 0: exactly the presence-only kernel. Foreign-script penalty (the same file): F = scr[9] (float bits); when
// F != 0, row m < 8 has the group mask GM = scr[12 + m], and entry i whose group g (4 bits at grp[i / 8], bits
// 4 (i % 8) ..; the table follows the Latin bitmap of act.scr, one for all rows) has its bit set in GM is shifted
// by F too, or by Fw = scr[10] when bit g of the allowed groups scr[11] is set. F == 0 or no bit: unchanged.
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
    const uint32_t* grp; // the token groups (4 bits per entry, shared by all rows, see above)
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
    const float F = __uint_as_float(scr[9]);
    const unsigned GM = F != 0.0f && mf < 8u ? scr[12 + mf] : 0u;
    const float FW = __uint_as_float(scr[10]);
    const unsigned GA = scr[11];
    const uint32_t* GR = p.grp;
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
            if (SL && ((scr[20 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u)
                s += B;
            if (GM != 0u)
            {
                const unsigned g = (GR[gi >> 3] >> (4u * (gi & 7u))) & 15u;
                if (((GM >> g) & 1u) != 0u)
                    s += ((GA >> g) & 1u) != 0u ? FW : F;
            }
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

// stage 2: exact rows (FP16 weights: the lm_head rescoring rows decoded from trellis at load) of the M candidates
// written into the logits; one warp per candidate, 8 per block.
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
    const uint32_t* grp; // as PenTopkP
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
    const float F = __uint_as_float(scr[9]);
    const unsigned GM = F != 0.0f && mf < 8u ? scr[12 + mf] : 0u;
    const float FW = __uint_as_float(scr[10]);
    const unsigned GA = scr[11];
    const uint32_t* GR = p.grp;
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
        else if (P != 0.0f || SL || GM != 0u || mine != 0u)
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
            if (SL && ((scr[20 + (gi >> 5)] >> (gi & 31u)) & 1u) != 0u)
                s += B;
            if (GM != 0u)
            {
                const unsigned g = (GR[gi >> 3] >> (4u * (gi & 7u))) & 15u;
                if (((GM >> g) & 1u) != 0u)
                    s += ((GA >> g) & 1u) != 0u ? FW : F;
            }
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
