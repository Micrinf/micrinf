// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Chunked prefill, attention layers (see dense_prefill.cuh): per-row kernels and the tensor-core attention.
#pragma once
#include <mma.h>

// ------------------------------------------------------------------------------------------------- attention
// attn_prep for row r (position p0 + r): grid (18, S), 64 threads
struct PfAttnPrepP
{
    AttnPrepP a; // qg / kv / qk / q at row 0; prm unused
    int p0;
    const int* pt; // page table of the KV rows (nullptr: contiguous)
};
template <int KQ>
__device__ __forceinline__ void pf_attn_prep(const PfAttnPrepP& pp)
{
    constexpr int HD = 256, RD = 64, NH = 16, NKV = 2, ID = 128, IH = 4;
    constexpr int ROW = kv_row_bytes<HD, KQ>();
    const AttnPrepP& p = pp.a;
    __shared__ float red[33];
    __shared__ float normed[HD];
    const int lid = threadIdx.x, hh = blockIdx.x, r = blockIdx.y;
    const int pos = pp.p0 + r;
    const bool isq = hh < NH;
    const int j = isq ? 0 : hh - NH;
    const half* qg = p.qg + (size_t)r * NH * 2 * HD;
    const half* kv = p.kv + (size_t)r * 2 * NKV * HD;
    const half* xr = isq ? qg + hh * 2 * HD : kv + j * HD;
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
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float inv_freq = exp2f(-(float(dd) / float(HALF)) * p.rb);
            float th = float(pos) * inv_freq, cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            rv = normed[d];
        o[i] = __half2float(__float2half(rv));
    }
    if (isq)
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            p.q[((size_t)r * NH + hh) * HD + lid * 4 + i] = __float2half(o[i]);
        return;
    }
    const size_t pr = kv_row(pp.pt, pos);
    kv_put4<HD, KQ>(p.kc + ((size_t)j * p.cap + pr) * ROW, lid, o);
    float vv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        vv[i] = __half2float(kv[NKV * HD + j * HD + lid * 4 + i]);
    kv_put4<HD, KQ>(p.vc + ((size_t)j * p.cap + pr) * ROW, lid, vv);
    if (j == 0 && p.ik != nullptr)
        for (int d = lid; d < ID; d += blockDim.x)
            p.ik[ik_row(pos) * ID + d] = p.qk[(size_t)r * 640 + IH * ID + d]; // ring (IK_RING)
}
KERNEL void __launch_bounds__(64) pf_attn_prep_f16(PfAttnPrepP p)
{
    PDL_START();
    pf_attn_prep<0>(p);
}
KERNEL void __launch_bounds__(64) pf_attn_prep_q8(PfAttnPrepP p)
{
    PDL_START();
    pf_attn_prep<32>(p);
}

// group keys g0 .. g0 + gridDim.x - 1 (idx_group_key with g from the block index)
struct PfGroupP
{
    IdxGroupP a;
    int g0;
    const int* pt; // page table (nullptr: contiguous)
};
KERNEL void __launch_bounds__(32) pf_group_key(PfGroupP pp)
{
    PDL_START();
    constexpr int ID = 128, RD = 64, HALF = 32;
    const IdxGroupP& p = pp.a;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, g = pp.g0 + blockIdx.x;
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
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float e = float(2 * dd) / float(RD);
            float invf = 1.0f / powf(p.theta, e);
            float f = float(g * 4) * invf;
            float cs = cosf(f), sn = sinf(f);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x2 * cs + x1 * sn;
        }
        else
            rv = normed[d];
        p.kg[kv_grp(pp.pt, g) * ID + d] = __float2half(rv);
    }
}

// indexer queries per row: grid (4, S)
struct PfIdxQP
{
    IdxQP a; // qk at row 0 (row stride 640), iq [S][4][128]
    int p0;
};
KERNEL void __launch_bounds__(32) pf_idx_q(PfIdxQP pp)
{
    PDL_START();
    constexpr int ID = 128, RD = 64, HALF = 32;
    const IdxQP& p = pp.a;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, h = blockIdx.x, r = blockIdx.y, pos = pp.p0 + r;
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        tx[i] = __half2float(p.qk[(size_t)r * 640 + h * ID + lid * 4 + i]);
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
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float inv_freq = exp2f(-(float(dd) / float(HALF)) * p.rb);
            float th = float(pos) * inv_freq, cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            rv = normed[d];
        p.iq[((size_t)r * 4 + h) * ID + d] = __float2half(rv);
    }
}

// per-row QSA selection from the head scores sc4 [S * 4][ldg] (fp32 dot products iq . kg from a GEMM): row r at
// position p = p0 + r has ng = (p + 1) / 4 complete groups; sparse when ng > 512: score[g] = sum_h relu(sc4) / sqrt(128),
// top 512 groups (descending, ties to the lower index) -> toks[r][i 4 + j] = 4 g_i + j, then the tail 4 ng .. p.
// grid (S), 1024 threads. Dense rows: nothing written (the attention kernel iterates 0 .. p).
struct PfSelectP
{
    float* sc4;
    int* toks; // [S][2048 + 4]
    float* sc; // unused
    int ldg;
    int p0;
    float isq;
};
KERNEL void __launch_bounds__(1024) pf_idx_select(PfSelectP p)
{
    PDL_START();
    constexpr int KG = 512;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int sh_cnt, sh_prefix, sh_need;
    __shared__ unsigned int chunk_eq[1024];
    __shared__ unsigned long long sel[KG];
    const unsigned tid = threadIdx.x;
    const int r = blockIdx.x, T = p.p0 + r + 1, ng = T / 4;
    if (ng <= KG)
        return;
    // the combined score of group g goes over head 0's score of g (read first by the same thread)
    float* sc = p.sc4 + (size_t)r * 4 * p.ldg;
    for (int g = tid; g < ng; g += 1024)
    {
        const float* s4 = p.sc4 + (size_t)r * 4 * p.ldg + g;
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h)
            tot = fmaxf(s4[(size_t)h * p.ldg], 0.0f) + tot;
        sc[g] = tot / p.isq;
    }
    __syncthreads();
    auto keyf = [&](int i) -> unsigned {
        unsigned b = __float_as_uint(sc[i]);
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
    int* toks = p.toks + (size_t)r * (KG * 4 + 4);
    if (tid < KG)
    {
        unsigned gi = 0xFFFFFFFFu - unsigned(sel[tid] & 0xFFFFFFFFull);
        for (int j = 0; j < 4; j++)
            toks[tid * 4 + j] = int(gi * 4 + j);
    }
    if ((int)tid < T - ng * 4)
        toks[KG * 4 + tid] = ng * 4 + tid;
}

// causal attention of row r (position p = p0 + r) for the 8 query heads of kv head blockIdx.x: dense over 0 .. p, or
// (ng > 512) over the row's QSA selection; warp w = query head kvh 8 + w; online softmax over its keys (lane: 8 dims);
// og = fp16(o) * sigmoid(gate). grid (2, S), 256 threads.
struct PfAttnP
{
    const half* q;   // [S][16][256]
    const uint8_t* kc;
    const uint8_t* vc;
    const int* toks; // [S][2052]
    const half* qg;  // [S][16][512]
    half* og;        // [S][4096]
    float scale;
    int cap;
    int p0;
    int S;
    const int* pt; // page table of the KV rows (nullptr: contiguous)
    int ctx;       // tokens a row may see at most (group bitmaps; 0: cap)
};
// dense rows: block (kv head, tile of AR rows), warp = query head; the K / V of a key are loaded once for the AR
// rows (causal: row r only takes keys <= its position). Rows past 2051 tokens (QSA): one row per block iteration.
constexpr int AR = 8;
template <int KQ>
__device__ __forceinline__ void pf_attn(const PfAttnP& p, int S)
{
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512;
    const int kvh = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * 8 + warp;
    const int r0 = blockIdx.y * AR, rn = min(AR, S - r0);
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    auto finish = [&](int r, float l, const float* o) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int d = lane * 8 + j;
            half ov = __float2half(o[j] / l);
            p.og[((size_t)r * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)r * 16 + head) * 2 * D + D + d]));
        }
    };
    auto loadq = [&](int r, float* qv) {
        uint4 v = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * 16 + head) * D + lane * 8);
        const half2* hh = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float2 f = __half22float2(hh[k]);
            qv[2 * k] = f.x * p.scale;
            qv[2 * k + 1] = f.y * p.scale;
        }
    };
    // dense part: rows whose context has <= 512 complete groups
    int nd = 0;
    while (nd < rn && (p.p0 + r0 + nd + 1) / 4 <= KG)
        ++nd;
    if (nd > 0)
    {
        float qv[AR][8], m[AR], l[AR], o[AR][8];
#pragma unroll
        for (int a = 0; a < AR; ++a)
        {
            if (a < nd)
                loadq(r0 + a, qv[a]);
            m[a] = -INFINITY;
            l[a] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                o[a][j] = 0.0f;
        }
        const int last = p.p0 + r0 + nd - 1; // the last row's position: keys 0 .. last
        for (int i = 0; i <= last; ++i)
        {
            float kk[8], vv[8];
            const size_t pi = kv_row(p.pt, i);
            kv_get8<KQ>(kb + pi * ROW, lane * 8, kk);
            kv_get8<KQ>(vb + pi * ROW, lane * 8, vv);
            float sc[AR];
#pragma unroll
            for (int a = 0; a < AR; ++a)
            {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    d = fmaf(qv[a][j], kk[j], d);
                sc[a] = d;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int a = 0; a < AR; ++a)
                    sc[a] += __shfl_xor_sync(0xffffffffu, sc[a], off);
#pragma unroll
            for (int a = 0; a < AR; ++a)
            {
                if (a >= nd || i > p.p0 + r0 + a)
                    continue;
                float nm = fmaxf(m[a], sc[a]);
                float f = __expf(m[a] - nm), e = __expf(sc[a] - nm);
                m[a] = nm;
                l[a] = l[a] * f + e;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    o[a][j] = o[a][j] * f + e * vv[j];
            }
        }
#pragma unroll
        for (int a = 0; a < AR; ++a)
            if (a < nd)
                finish(r0 + a, l[a], o[a]);
    }
    // sparse rows
    for (int a = nd; a < rn; ++a)
    {
        const int r = r0 + a, T = p.p0 + r + 1, ng = T / 4;
        const int n = KG * 4 + (T - ng * 4);
        const int* toks = p.toks + (size_t)r * (KG * 4 + 4);
        float qv[8];
        loadq(r, qv);
        float mm = -INFINITY, ll = 0.0f, oo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < n; ++i)
        {
            const size_t ps = kv_row(p.pt, toks[i]);
            float kk[8], vv[8];
            kv_get8<KQ>(kb + ps * ROW, lane * 8, kk);
            kv_get8<KQ>(vb + ps * ROW, lane * 8, vv);
            float sc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sc = fmaf(qv[j], kk[j], sc);
            sc = warp_sum(sc);
            float nm = fmaxf(mm, sc);
            float f = __expf(mm - nm), e = __expf(sc - nm);
            mm = nm;
            ll = ll * f + e;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                oo[j] = oo[j] * f + e * vv[j];
        }
        finish(r, ll, oo);
    }
}
KERNEL void __launch_bounds__(256) pf_attn_f16(PfAttnP p)
{
    PDL_START();
    pf_attn<0>(p, p.S);
}
KERNEL void __launch_bounds__(256) pf_attn_q8(PfAttnP p)
{
    PDL_START();
    pf_attn<32>(p, p.S);
}

// Tensor-core attention of one row (position p0 + r) for the 8 query heads of kv head blockIdx.x: Q (8 heads, padded to
// 16) x K^T and P x V with WMMA over tiles of 64 keys (gathered for QSA rows, 0 .. p for dense rows), the online
// softmax in shared memory, O accumulated in shared memory. grid (2, S), 128 threads (4 warps).
constexpr int TA_K = 64;      // keys per tile
constexpr int TA_LD = 256 + 8; // padded fp16 row
struct TaSmem
{
    half q[16 * TA_LD];
    half k[TA_K * TA_LD];
    half v[TA_K * TA_LD];
    float s[16 * TA_K];
    half pm[16 * (TA_K + 8)];
    float o[16 * 256];
    float m[16], l[16], alpha[16];
};
template <int KQ>
__device__ __forceinline__ void pf_attn_tc(const PfAttnP& p)
{
    using namespace nvcuda;
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512;
    extern __shared__ __align__(32) uint8_t smraw[];
    TaSmem& sm = *reinterpret_cast<TaSmem*>(smraw);
    const int kvh = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int pos = p.p0 + r, T = pos + 1, ng = T / 4;
    const bool sparse = ng > KG;
    const int n = sparse ? KG * 4 + (T - ng * 4) : T;
    const int* toks = p.toks + (size_t)r * (KG * 4 + 4);
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    // Q (scaled), rows 8..15 zero
    for (int e = tid; e < 16 * D / 8; e += 128)
    {
        int row = e / (D / 8), c = (e % (D / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < 8)
        {
            uint4 raw = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * 16 + kvh * 8 + row) * D + c);
            half2* h2 = reinterpret_cast<half2*>(&raw);
            const half2 sc = __float2half2_rn(p.scale);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                h2[j] = __hmul2(h2[j], sc);
            v = raw;
        }
        *reinterpret_cast<uint4*>(&sm.q[row * TA_LD + c]) = v;
    }
    for (int e = tid; e < 16 * D; e += 128)
        sm.o[e] = 0.0f;
    if (tid < 16)
    {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    for (int k0 = 0; k0 < n; k0 += TA_K)
    {
        const int kn = min(TA_K, n - k0);
        __syncthreads();
        // gather the K / V rows of the tile as fp16 (zero rows past kn): 64 keys x 8 chunks of 32 dims
        for (int e = tid; e < TA_K * 8; e += 128)
        {
            int kk = e >> 3, c = (e & 7) * 32;
            half* kd = &sm.k[kk * TA_LD + c];
            half* vd = &sm.v[kk * TA_LD + c];
            if (kk < kn)
            {
                const size_t ps = kv_row(p.pt, sparse ? toks[k0 + kk] : k0 + kk);
                const uint8_t* kr = kb + ps * ROW;
                const uint8_t* vr = vb + ps * ROW;
                if constexpr (KQ == 0)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        reinterpret_cast<uint4*>(kd)[j] = *reinterpret_cast<const uint4*>(kr + 2 * c + 16 * j);
                        reinterpret_cast<uint4*>(vd)[j] = *reinterpret_cast<const uint4*>(vr + 2 * c + 16 * j);
                    }
                }
                else
                {
                    const half2 ks = __half2half2(reinterpret_cast<const half*>(kr + D)[c / KQ]);
                    const half2 vs = __half2half2(reinterpret_cast<const half*>(vr + D)[c / KQ]);
                    // 32 int8 values per matrix: two 16-byte loads, half2 products (exact int8 x fp16, one rounding
                    // as before), 16-byte stores
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                    {
                        uint4 qk = *reinterpret_cast<const uint4*>(kr + c + 16 * j);
                        uint4 qv = *reinterpret_cast<const uint4*>(vr + c + 16 * j);
                        const int8_t* a = reinterpret_cast<const int8_t*>(&qk);
                        const int8_t* b = reinterpret_cast<const int8_t*>(&qv);
                        half2 ko[8], vo[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                        {
                            ko[t] = __hmul2(__floats2half2_rn(float(a[2 * t]), float(a[2 * t + 1])), ks);
                            vo[t] = __hmul2(__floats2half2_rn(float(b[2 * t]), float(b[2 * t + 1])), vs);
                        }
                        reinterpret_cast<uint4*>(kd)[2 * j] = *reinterpret_cast<const uint4*>(&ko[0]);
                        reinterpret_cast<uint4*>(kd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&ko[4]);
                        reinterpret_cast<uint4*>(vd)[2 * j] = *reinterpret_cast<const uint4*>(&vo[0]);
                        reinterpret_cast<uint4*>(vd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&vo[4]);
                    }
                }
            }
            else
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    reinterpret_cast<uint4*>(kd)[j] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(vd)[j] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();
        // S[16][64] = Q K^T: warp w -> keys 16 w .. 16 w + 15
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
            for (int d0 = 0; d0 < D; d0 += 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, &sm.q[d0], TA_LD);
                wmma::load_matrix_sync(b, &sm.k[(warp * 16) * TA_LD + d0], TA_LD);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&sm.s[warp * 16], acc, TA_K, wmma::mem_row_major);
        }
        __syncthreads();
        // online softmax: warp-per-row for rows 0..7 (2 rows per warp), lanes over 64 keys (2 each)
        for (int row = warp; row < 8; row += 4)
        {
            const int lane = tid & 31;
            float v0 = lane < kn ? sm.s[row * TA_K + lane] : -INFINITY;
            float v1 = lane + 32 < kn ? sm.s[row * TA_K + lane + 32] : -INFINITY;
            float mx = warp_max(fmaxf(v0, v1));
            float mold = sm.m[row];
            float mnew = fmaxf(mold, mx);
            float e0 = lane < kn ? __expf(v0 - mnew) : 0.0f;
            float e1 = lane + 32 < kn ? __expf(v1 - mnew) : 0.0f;
            float sum = warp_sum(e0 + e1);
            sm.pm[row * (TA_K + 8) + lane] = __float2half(e0);
            sm.pm[row * (TA_K + 8) + lane + 32] = __float2half(e1);
            if (lane == 0)
            {
                float a = __expf(mold - mnew);
                sm.alpha[row] = a;
                sm.l[row] = sm.l[row] * a + sum;
                sm.m[row] = mnew;
            }
        }
        for (int e = tid; e < 8 * (TA_K + 8); e += 128)
            sm.pm[8 * (TA_K + 8) + e] = __float2half(0.0f);
        __syncthreads();
        // O = O * alpha + P V: warp w -> dims 64 w .. 64 w + 63 (4 tiles of 16)
        for (int e = tid; e < 8 * D; e += 128)
            sm.o[e] *= sm.alpha[e / D];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int d0 = warp * 64 + j * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &sm.o[d0], D, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < TA_K; kk += 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm.pm[kk], TA_K + 8);
                wmma::load_matrix_sync(b, &sm.v[kk * TA_LD + d0], TA_LD);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&sm.o[d0], acc, D, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int e = tid; e < 8 * D; e += 128)
    {
        int row = e / D, d = e % D;
        int head = kvh * 8 + row;
        half ov = __float2half(sm.o[e] / sm.l[row]);
        p.og[((size_t)r * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)r * 16 + head) * 2 * D + D + d]));
    }
}
// Two consecutive rows (A = position p, B = p + 1) per block: the 16 query rows of the MMA are A's 8 heads and B's 8
// heads, so every gathered K / V tile serves both. Phase 1 walks A's keys (B masked where its selection lacks the
// key), phase 2 the keys of B that A lacks (A masked). The QSA selections of adjacent rows overlap mostly, so the K / V
// traffic per row is about halved. Membership of key t for a row at position pos with ng groups: dense rows t <= pos;
// QSA rows t >= 4 ng (tail, t <= pos) or its group selected (a bitmap over groups in shared memory).
// Dynamic shared memory: TaSmem, then two bitmaps of gw words and B's extra key list (2052 ints).
__device__ __forceinline__ bool ta_member(int t, int pos, bool sparse, int ng, const uint32_t* bm)
{
    if (t > pos)
        return false;
    if (!sparse || t >= 4 * ng)
        return true;
    const int g = t >> 2;
    return (bm[g >> 5] >> (g & 31)) & 1u;
}
template <int KQ, int NT, int TK>
__device__ __forceinline__ void ta_gather(half* smk, half* smv, const uint8_t* kb, const uint8_t* vb, const int* keys,
    int k0, int kn, int tid, const int* pt)
{
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>();
    for (int e = tid; e < TK * 8; e += NT)
    {
        int kk = e >> 3, c = (e & 7) * 32;
        half* kd = &smk[kk * TA_LD + c];
        half* vd = &smv[kk * TA_LD + c];
        if (kk < kn)
        {
            const size_t ps = kv_row(pt, keys != nullptr ? keys[k0 + kk] : k0 + kk);
            const uint8_t* kr = kb + ps * ROW;
            const uint8_t* vr = vb + ps * ROW;
            if constexpr (KQ == 0)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    reinterpret_cast<uint4*>(kd)[j] = *reinterpret_cast<const uint4*>(kr + 2 * c + 16 * j);
                    reinterpret_cast<uint4*>(vd)[j] = *reinterpret_cast<const uint4*>(vr + 2 * c + 16 * j);
                }
            }
            else
            {
                const half2 ks = __half2half2(reinterpret_cast<const half*>(kr + D)[c / KQ]);
                const half2 vs = __half2half2(reinterpret_cast<const half*>(vr + D)[c / KQ]);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    uint4 qk = *reinterpret_cast<const uint4*>(kr + c + 16 * j);
                    uint4 qv = *reinterpret_cast<const uint4*>(vr + c + 16 * j);
                    const int8_t* a = reinterpret_cast<const int8_t*>(&qk);
                    const int8_t* b = reinterpret_cast<const int8_t*>(&qv);
                    half2 ko[8], vo[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                    {
                        ko[t] = __hmul2(__floats2half2_rn(float(a[2 * t]), float(a[2 * t + 1])), ks);
                        vo[t] = __hmul2(__floats2half2_rn(float(b[2 * t]), float(b[2 * t + 1])), vs);
                    }
                    reinterpret_cast<uint4*>(kd)[2 * j] = *reinterpret_cast<const uint4*>(&ko[0]);
                    reinterpret_cast<uint4*>(kd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&ko[4]);
                    reinterpret_cast<uint4*>(vd)[2 * j] = *reinterpret_cast<const uint4*>(&vo[0]);
                    reinterpret_cast<uint4*>(vd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&vo[4]);
                }
            }
        }
        else
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                reinterpret_cast<uint4*>(kd)[j] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(vd)[j] = make_uint4(0, 0, 0, 0);
            }
        }
    }
}
template <int R, int TK>
struct TaSmemR
{
    half q[8 * R * TA_LD];
    half k[TK * TA_LD];
    half v[TK * TA_LD];
    float s[8 * R * TK];
    half pm[8 * R * (TK + 8)];
    float o[8 * R * 256];
    float m[8 * R], l[8 * R], alpha[8 * R];
};
// R consecutive rows per block (positions p .. p + R - 1): the 8 R query rows (8 heads per row) share every gathered
// K / V tile. Phase i walks the keys of row i that rows 0 .. i-1 lack; each row masks the keys outside its own set.
// Dynamic shared memory: TaSmemR<R, TK>, R group bitmaps of gw words, one extra-key list (2052 ints).
template <int KQ, int R, int NT, int TK>
__device__ __forceinline__ void pf_attn_tcr(const PfAttnP& p)
{
    using namespace nvcuda;
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512, QR = 8 * R, MT = QR / 16, NW = NT / 32;
    extern __shared__ __align__(32) uint8_t smraw[];
    TaSmemR<R, TK>& sm = *reinterpret_cast<TaSmemR<R, TK>*>(smraw);
    const int gw = ((p.ctx > 0 ? p.ctx : p.cap) / 4 + 31) / 32;
    uint32_t* bm = reinterpret_cast<uint32_t*>(smraw + sizeof(TaSmemR<R, TK>));
    int* extra = reinterpret_cast<int*>(bm + R * gw);
    __shared__ unsigned char mk[R][TK];
    __shared__ int nextra;
    __shared__ int rescale;
    const int kvh = blockIdx.x, r0 = R * blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nr = min(R, p.S - r0);
    int pos[R], ng[R], nk[R];
    bool sp[R];
    const int* toks[R];
    bool anysp = false;
#pragma unroll
    for (int j = 0; j < R; ++j)
    {
        pos[j] = p.p0 + r0 + j;
        ng[j] = (pos[j] + 1) / 4;
        sp[j] = j < nr && ng[j] > KG;
        nk[j] = j >= nr ? 0 : (sp[j] ? KG * 4 + (pos[j] + 1 - ng[j] * 4) : pos[j] + 1);
        toks[j] = p.toks + (size_t)(r0 + j) * (KG * 4 + 4);
        anysp |= sp[j];
    }
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    if (anysp)
    {
        for (int i = tid; i < R * gw; i += NT)
            bm[i] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < R; ++j)
            if (sp[j])
                for (int i = tid; i < KG; i += NT)
                {
                    int g = toks[j][4 * i] >> 2;
                    atomicOr(&bm[j * gw + (g >> 5)], 1u << (g & 31));
                }
    }
    // Q (scaled): row 8 j + hd = head hd of row j (zero past nr)
    for (int e = tid; e < QR * D / 8; e += NT)
    {
        int row = e / (D / 8), c = (e % (D / 8)) * 8, j = row >> 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < nr)
        {
            uint4 raw = *reinterpret_cast<const uint4*>(p.q + ((size_t)(r0 + j) * 16 + kvh * 8 + (row & 7)) * D + c);
            half2* h2 = reinterpret_cast<half2*>(&raw);
            const half2 sc = __float2half2_rn(p.scale);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                h2[q] = __hmul2(h2[q], sc);
            v = raw;
        }
        *reinterpret_cast<uint4*>(&sm.q[row * TA_LD + c]) = v;
    }
    for (int e = tid; e < QR * D; e += NT)
        sm.o[e] = 0.0f;
    if (tid < QR)
    {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    __syncthreads();
    for (int phase = 0; phase < nr; ++phase)
    {
        int n;
        const int* keys;
        if (phase == 0)
        {
            n = nk[0];
            keys = sp[0] ? toks[0] : nullptr;
        }
        else
        {
            // keys of row `phase` that the rows before it lack (ordered compaction by warp 0)
            if (warp == 0)
            {
                int cnt = 0;
                if (!sp[phase] && !sp[phase - 1])
                {
                    cnt = 1;
                    if (lane == 0)
                        extra[0] = pos[phase];
                }
                else
                {
                    for (int i0 = 0; i0 < nk[phase]; i0 += 32)
                    {
                        int i = i0 + lane;
                        int t = i < nk[phase] ? (sp[phase] ? toks[phase][i] : i) : 0;
                        bool take = i < nk[phase];
#pragma unroll
                        for (int j = 0; j < R; ++j)
                            if (j < phase)
                                take = take && !ta_member(t, pos[j], sp[j], ng[j], bm + j * gw);
                        unsigned bal = __ballot_sync(0xffffffffu, take);
                        if (take)
                            extra[cnt + __popc(bal & ((1u << lane) - 1u))] = t;
                        cnt += __popc(bal);
                    }
                }
                if (lane == 0)
                    nextra = cnt;
            }
            __syncthreads();
            n = nextra;
            keys = extra;
        }
        for (int k0 = 0; k0 < n; k0 += TK)
        {
            const int kn = min(TK, n - k0);
            __syncthreads();
            ta_gather<KQ, NT, TK>(sm.k, sm.v, kb, vb, keys, k0, kn, tid, p.pt);
            for (int kk = tid; kk < TK; kk += NT)
            {
                bool in = kk < kn;
                int t = in ? (keys != nullptr ? keys[k0 + kk] : k0 + kk) : 0;
#pragma unroll
                for (int j = 0; j < R; ++j)
                    mk[j][kk] = in && j < nr && j >= phase && (j == phase || ta_member(t, pos[j], sp[j], ng[j], bm + j * gw));
            }
            __syncthreads();
            for (int task = warp; task < MT * (TK / 16); task += NW)
            {
                const int mt = task / (TK / 16), kt = task % (TK / 16);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
                for (int d0 = 0; d0 < D; d0 += 16)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &sm.q[mt * 16 * TA_LD + d0], TA_LD);
                    wmma::load_matrix_sync(b, &sm.k[(kt * 16) * TA_LD + d0], TA_LD);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&sm.s[mt * 16 * TK + kt * 16], acc, TK, wmma::mem_row_major);
            }
            if (tid == 0)
                rescale = 0;
            __syncthreads();
            for (int row = warp; row < QR; row += NW)
            {
                const unsigned char* m = mk[row >> 3];
                const bool two = TK == 64;
                float v0 = m[lane] ? sm.s[row * TK + lane] : -INFINITY;
                float v1 = two && m[two ? lane + 32 : 0] ? sm.s[row * TK + (two ? lane + 32 : 0)] : -INFINITY;
                float mx = warp_max(fmaxf(v0, v1));
                float mold = sm.m[row];
                float mnew = fmaxf(mold, mx);
                bool live = mnew != -INFINITY;
                float e0 = m[lane] ? __expf(v0 - mnew) : 0.0f;
                float e1 = two && m[two ? lane + 32 : 0] ? __expf(v1 - mnew) : 0.0f;
                float sum = warp_sum(e0 + e1);
                sm.pm[row * (TK + 8) + lane] = __float2half(e0);
                if (two)
                    sm.pm[row * (TK + 8) + lane + 32] = __float2half(e1);
                if (lane == 0)
                {
                    float a = live ? __expf(mold - mnew) : 1.0f;
                    sm.alpha[row] = a;
                    if (a != 1.0f)
                        rescale = 1;
                    sm.l[row] = sm.l[row] * a + sum;
                    sm.m[row] = mnew;
                }
            }
            __syncthreads();
            // O *= alpha, skipped when no row's running max moved (block-uniform flag)
            if (rescale)
            {
                for (int e = tid; e < QR * D; e += NT)
                    sm.o[e] *= sm.alpha[e / D];
                __syncthreads();
            }
            for (int task = warp; task < MT * (D / 16); task += NW)
                {
                    const int mt = task / (D / 16), d0 = (task % (D / 16)) * 16;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                    wmma::load_matrix_sync(acc, &sm.o[mt * 16 * D + d0], D, wmma::mem_row_major);
#pragma unroll
                    for (int kk = 0; kk < TK; kk += 16)
                    {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                        wmma::load_matrix_sync(a, &sm.pm[mt * 16 * (TK + 8) + kk], TK + 8);
                        wmma::load_matrix_sync(b, &sm.v[kk * TA_LD + d0], TA_LD);
                        wmma::mma_sync(acc, a, b, acc);
                    }
                    wmma::store_matrix_sync(&sm.o[mt * 16 * D + d0], acc, D, wmma::mem_row_major);
                }
        }
    }
    __syncthreads();
    for (int e = tid; e < QR * D; e += NT)
    {
        int row = e / D, d = e % D, j = row >> 3;
        if (j >= nr)
            break;
        int rr = r0 + j;
        int head = kvh * 8 + (row & 7);
        half ov = __float2half(sm.o[e] / sm.l[row]);
        p.og[((size_t)rr * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)rr * 16 + head) * 2 * D + D + d]));
    }
}
KERNEL void __launch_bounds__(128) pf_attn_tc2_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 2, 128, 64>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc2_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 2, 128, 64>(p);
}
// 32-key tiles (GPUs with ~100 KB of shared memory per block, e.g. sm_86)
KERNEL void __launch_bounds__(128) pf_attn_tc2s_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 2, 128, 32>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc2s_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 2, 128, 32>(p);
}
KERNEL void __launch_bounds__(256) pf_attn_tc4_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 4, 256, 32>(p);
}
KERNEL void __launch_bounds__(256) pf_attn_tc4_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 4, 256, 32>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tc<0>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tc<32>(p);
}
