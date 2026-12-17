// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The attention layer of a decode pass: RoPE and KV write, the indexer (group keys, scores, top-k selection), the
// one-query attention (dense and QSA-sparse, fp16 and int8 KV), for one sequence and batched over sequences.
// Portions derived from Apple MLX (MIT license, Copyright (c) 2023 Apple Inc.; see NOTICE).
#pragma once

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

// ---- batched decode (run/batch.rs): the attention kernels for the rows of different sequences in one launch, row r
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
