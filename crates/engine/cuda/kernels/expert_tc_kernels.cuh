// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The kernels of expert_tc.cuh (included by kernels.cu after exp_rows / rec_layout).
#pragma once

// Records of other formats (FP16 / INT8 / INT4: a few in a trellis store) on the CUDA cores, 4 rows per call (float
// activations in shared memory). Not inlined: keeps the tensor-core path's registers low.
__device__ __noinline__ void exp_tc_plain(int f, const uint8_t* v, const void* sc, int row0, int nrows, const float* act,
    int cols, int k, int lane, float* outf, half* outh)
{
    const int list[4] = {k, 0, 0, 0};
    for (int q = 0; q < nrows; q += 4)
    {
        if (cols == 2048)
            exp_rows<1, 16, 1024>(f, v, sc, row0 + q, act, 2048, 2048, lane, list, outf, outh);
        else
            exp_rows<1, 4, 2048>(f, v, sc, row0 + q, act, 512, 512, lane, list, outf, outh);
    }
}

struct ExpATcP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const half* x;
    const uint32_t* xq; // B per token (etc::kGU_BWORDS)
    const float2* xs;   // per token (1 / S, -)
    float* gu;
};
struct ExpBTcP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* act;
    const uint32_t* aq; // B per routed pair (etc::kDN_BWORDS)
    const float2* as;   // per routed pair (1 / S, -)
    half* y;
};

namespace etc
{
//! The block's share of a projection: RG row groups (4 rows each) of SEGS segments; U state parts per half segment.
//! Each warp: one 16-row tile (4 row groups), segments 4 q .. 4 q + 3 (lane c: segment 4 q + c), part u: slot c
//! states [64 u / U, 64 (u + 1) / U), slot c + 4 the same + 64.
template <int K, int SEGS, int U>
struct Tile
{
    static constexpr int kW = words<K>();
    static constexpr int kP = period<K>();
    static constexpr int kStates = 64 / U;          // per stream
    static constexpr int kNP = kStates / kP;        // periods per stream
    static constexpr int kNS = kNP < kSTAGES ? kNP : kSTAGES;
    static constexpr int kSpan = kStates * K / 32;  // words between stream starts
    static constexpr int kRun = 4 * SEGS;           // words per (row group, word): 4 rows x SEGS segments
    static constexpr int kCh = kRun / 4;            // 16-byte chunks per (row group, word)

    //! Smem word index of (row group, word, row, segment): gate_up (SEGS 16) swizzles the 16-byte chunks (segments
    //! ^ 4 (r >> 1) ^ 8 (rg & 1)) so the 32 lanes of a load hit distinct banks; down (SEGS 4) needs none.
    __device__ static __forceinline__ int chunk_swz(int rg, int r)
    {
        return SEGS == 16 ? ((r >> 1) ^ (2 * (rg & 1))) : 0;
    }

    //! Copies words [W0, W1) of all RG row groups (cp.async; no commit). Thread t copies chunk t % kCh of every
    //! (NT / kCh)-th (row group, word) pair: constant divisors only.
    template <int RG, int NT, int W0, int W1>
    __device__ static __forceinline__ void load(uint32_t* sw, const uint4* src, int tid)
    {
        if constexpr (W1 > W0)
        {
            constexpr int kNW = W1 - W0;
            constexpr int kStep = NT / kCh;
            const int ch = tid % kCh;
            const int r = SEGS == 16 ? ch >> 2 : 0;
#pragma unroll 4
            for (int j = tid / kCh; j < RG * kNW; j += kStep)
            {
                const int rg = j / kNW, w = W0 + j % kNW;
                const int base = (rg * kW + w) * kCh;
                cp16(sw + 4 * (base + (ch ^ chunk_swz(rg, r))), src + base + ch);
            }
        }
    }
    //! Stage S: the words of periods [S NP / NS, (S + 1) NP / NS) of all 2 U streams (stream b starts at word b kSpan;
    //! a stream's last window word is the next stream's first, loaded by that stream's stage 0).
    template <int RG, int NT, int S, int B = 0>
    __device__ static __forceinline__ void stage_load(uint32_t* sw, const uint4* src, int tid)
    {
        constexpr int a0 = S == 0 ? 0 : (S * kNP / kNS) * (kP * K / 32) + 1;
        constexpr int a1 = (S + 1) * kNP / kNS * (kP * K / 32) + 1;
        constexpr int e = B == 2 * U - 1 ? B * kSpan + a1 : (B * kSpan + a1 < (B + 1) * kSpan ? B * kSpan + a1 : (B + 1) * kSpan);
        load<RG, NT, B * kSpan + a0, e>(sw, src, tid);
        if constexpr (B + 1 < 2 * U)
            stage_load<RG, NT, S, B + 1>(sw, src, tid);
        else
            cp_commit();
    }
    template <int RG, int NT>
    __device__ static __forceinline__ void load_all(uint32_t* sw, const uint4* src, int tid)
    {
        stage_load<RG, NT, 0>(sw, src, tid);
        if constexpr (kNS > 1)
            stage_load<RG, NT, 1 % kNS>(sw, src, tid);
        if constexpr (kNS > 2)
            stage_load<RG, NT, 2 % kNS>(sw, src, tid);
        if constexpr (kNS > 3)
            stage_load<RG, NT, 3 % kNS>(sw, src, tid);
    }

    //! The tile: rows g, g + 8 of row groups rg0.. (in the block), segments 4 q + c, part u; B of the lane's column
    //! (its pair's quantized vector, global memory).
    __device__ static __forceinline__ void run(int (&acc)[2][4], const uint32_t* sw, const uint32_t* sb, int rg0, int q, int u, int lane)
    {
        const int g = lane >> 2, c = lane & 3;
        const uint32_t* row[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int rg = rg0 + (g + 8 * i) / 4, r = (g + 8 * i) & 3;
            const int seg = 4 * q + c;
            row[i] = sw + (rg * kW + u * kSpan) * kRun + 4 * ((r * SEGS + seg) / 4 ^ chunk_swz(rg, r)) + (seg & 3);
        }
        const uint32_t* b = sb + (4 * q + c) * kDN_ROW + u * kStates;
        // column g: pair g / 2, hi (even) / lo (odd)
        const uint32_t selA = g & 1 ? 0x0000u : 0x1111u, selB = g & 1 ? 0x2222u : 0x3333u;
#pragma unroll 1
        for (int s = 0; s < kNS; ++s)
        {
            const int left = kNS - 1 - s;
            if (left >= 3)
                cp_wait<3>();
            else if (left == 2)
                cp_wait<2>();
            else if (left == 1)
                cp_wait<1>();
            else
                cp_wait<0>();
            __syncthreads();
            run_periods(acc, row[0], row[1], b, selA, selB, s * kNP / kNS, (s + 1) * kNP / kNS);
        }
    }

    //! The A words and B of periods [p0, p1) of the tile's streams (slot c + 4: 64 states further, 2 K words).
    __device__ static __forceinline__ void run_periods(int (&acc)[2][4], const uint32_t* row0, const uint32_t* row1,
        const uint32_t* b, uint32_t selA, uint32_t selB, int p0, int p1)
    {
        const uint32_t* row[2] = {row0, row1};
        constexpr int kNW = kP * K / 32 + 1;
#pragma unroll 1
        for (int p = p0; p < p1; ++p)
        {
            uint32_t bw[kP];
#pragma unroll
            for (int j = 0; j < kP; j += 4)
            {
                const uint4 v = *reinterpret_cast<const uint4*>(b + p * kP + j);
                bw[j] = v.x;
                bw[j + 1] = v.y;
                bw[j + 2] = v.z;
                bw[j + 3] = v.w;
            }
            uint32_t wa[2][kNW], wb[2][kNW];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int w = 0; w < kNW; ++w)
                {
                    wa[i][w] = row[i][(p * (kNW - 1) + w) * kRun];
                    wb[i][w] = row[i][(2 * K + p * (kNW - 1) + w) * kRun];
                }
            period_steps<K>(acc, wa, wb, bw, selA, selB, std::make_integer_sequence<int, kP>{});
        }
    }
};

//! Pairs of a multi-row pass that chose the same expert share one decode: the block of the 1st, 5th, .. occurrence
//! of an expert handles it and the next 3 (columns 2n, 2n + 1 of the mma: pair n's hi / lo). Returns the pair count
//! (0: not a leader); list: the pairs. Warp 0 scans idx (ballots), the block reads the result.
__device__ __forceinline__ int pair_group(const int* idx, int k, int np, int e, int (&list)[4], int* sh)
{
    if (np <= 8) // one row: its 8 experts are distinct
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            list[i] = k;
        return 1;
    }
    if (threadIdx.x < 32)
    {
        const int lane = threadIdx.x;
        constexpr int kMaxChunks = 8; // np <= 8 BM = 256
        int v[kMaxChunks];
#pragma unroll
        for (int i = 0; i < kMaxChunks; ++i)
            v[i] = 32 * i + lane < np ? __ldg(idx + 32 * i + lane) : -1;
        int before = 0, n = 0;
#pragma unroll
        for (int i = 0; i < kMaxChunks; ++i)
        {
            const int q0 = 32 * i;
            const unsigned m = __ballot_sync(0xffffffffu, v[i] == e);
            const int kk = k - q0; // pairs before k in this chunk: bits < kk
            if (kk > 0)
                before += __popc(kk >= 32 ? m : m & ((1u << kk) - 1u));
            unsigned rest = kk >= 32 ? 0u : (kk <= 0 ? m : m & ~((1u << kk) - 1u));
            while (rest != 0u && n < 4)
            {
                const int b = __ffs(rest) - 1;
                rest &= rest - 1u;
                if (lane == 0)
                    sh[1 + n] = q0 + b;
                ++n;
            }
        }
        if (lane == 0)
            sh[0] = before % 4 == 0 ? n : 0;
    }
    __syncthreads();
    const int cnt = sh[0];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        list[i] = sh[1 + (i < cnt ? i : 0)];
    return cnt;
}

//! hi / lo columns of rows g and g + 8 for the lane's pair c.
__device__ __forceinline__ float2 tile_rows(const int (&acc)[2][4])
{
    return make_float2(float(acc[0][0] + acc[1][0]) * 256.0f + float(acc[0][1] + acc[1][1]),
        float(acc[0][2] + acc[1][2]) * 256.0f + float(acc[0][3] + acc[1][3]));
}
//! Sum of q of a quantized vector: the per-warp partials in its pads.
__device__ __forceinline__ int qsum(const uint32_t* bq, bool gate_up)
{
    int sq = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
        sq += static_cast<int>(__ldg(bq + (gate_up ? 2 * i * kDN_ROW + 64 : (i & 3) * kDN_ROW + 64 + (i >> 2))));
    return sq;
}

//! gate_up: block = 16 rows (4 row groups), 4 warps = the quarters q of the row (segments 4q..4q+3), U = 1.
template <int K>
__device__ __forceinline__ void gu_body(const ExpATcP& p, const uint8_t* base, const RecLayout& L, const int (&list)[4], int cnt, uint32_t* sw, uint32_t* sb)
{
    using T = Tile<K, 16, 1>;
    const int tid = threadIdx.x, lane = tid & 31, q = tid >> 5, g = lane >> 2, c = lane & 3;
    const int r0 = blockIdx.x * 16;
    const uint4* src = reinterpret_cast<const uint4*>(base + L.guv) + (r0 >> 2) * T::kW * T::kCh;
    for (int n = 0; n < cnt; ++n)
    {
        const uint4* bsrc = reinterpret_cast<const uint4*>(p.xq + (list[n] >> 3) * kGU_BWORDS);
        for (int i = tid; i < kGU_BWORDS / 4; i += 128)
            cp16(sb + n * kGU_BWORDS + 4 * i, bsrc + i);
    }
    T::template load_all<4, 128>(sw, src, tid);
    int acc[2][4] = {};
    T::run(acc, sw, sb + ((g >> 1) < cnt ? g >> 1 : 0) * kGU_BWORDS, 0, q, 0, lane);
    __shared__ float red[3][4][16];
    const float2 d = tile_rows(acc);
    if (q > 0)
    {
        red[q - 1][c][g] = d.x;
        red[q - 1][c][g + 8] = d.y;
    }
    __syncthreads();
    if (q == 0 && c < cnt)
    {
        const int k = list[c], tok = k >> 3;
        const float sq = float(qsum(p.xq + tok * kGU_BWORDS, true));
        const float invS = p.xs[tok].x;
        const float* sc = reinterpret_cast<const float*>(base + L.gus);
        const float norm = sqrtf(2048.0f);
        p.gu[k * 1024 + r0 + g] = finish(d.x + red[0][c][g] + red[1][c][g] + red[2][c][g], invS, sq, sc[r0 + g], norm);
        p.gu[k * 1024 + r0 + g + 8]
            = finish(d.y + red[0][c][g + 8] + red[1][c][g + 8] + red[2][c][g + 8], invS, sq, sc[r0 + g + 8], norm);
    }
}

//! down: block = 32 rows (8 row groups), 4 warps = 2 tiles x the 2 parts u of the states, U = 2.
template <int K>
__device__ __forceinline__ void dn_body(const ExpBTcP& p, const uint8_t* base, const RecLayout& L, const int (&list)[4], int cnt, uint32_t* sw, uint32_t* sb)
{
    using T = Tile<K, 4, 2>;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = warp >> 1, u = warp & 1, g = lane >> 2, c = lane & 3;
    const int r0 = blockIdx.x * 32;
    const uint4* src = reinterpret_cast<const uint4*>(base + L.dnv) + (r0 >> 2) * T::kW * T::kCh;
    for (int n = 0; n < cnt; ++n)
    {
        const uint4* bsrc = reinterpret_cast<const uint4*>(p.aq + list[n] * kDN_BWORDS);
        for (int i = tid; i < kDN_BWORDS / 4; i += 128)
            cp16(sb + n * kDN_BWORDS + 4 * i, bsrc + i);
    }
    T::template load_all<8, 128>(sw, src, tid);
    int acc[2][4] = {};
    T::run(acc, sw, sb + ((g >> 1) < cnt ? g >> 1 : 0) * kDN_BWORDS, 4 * m, 0, u, lane);
    __shared__ float red[2][4][16];
    const float2 d = tile_rows(acc);
    if (u == 1)
    {
        red[m][c][g] = d.x;
        red[m][c][g + 8] = d.y;
    }
    __syncthreads();
    if (u == 0 && c < cnt)
    {
        const int k = list[c];
        const float sq = float(qsum(p.aq + k * kDN_BWORDS, false));
        const int row0 = r0 + 16 * m + g;
        const float invS = p.as[k].x;
        const float* sc = reinterpret_cast<const float*>(base + L.dns);
        const float norm = sqrtf(512.0f);
        p.y[k * 2048 + row0] = __float2half(finish(d.x + red[m][c][g], invS, sq, sc[row0], norm));
        p.y[k * 2048 + row0 + 8] = __float2half(finish(d.y + red[m][c][g + 8], invS, sq, sc[row0 + 8], norm));
    }
}
} // namespace etc

// gate_up on the tensor cores: grid (64, 8 rows), 128 threads (4 warps: the quarters of 16 rows).
#ifndef ETC_MINB
#define ETC_MINB 5
#endif
KERNEL void __launch_bounds__(128, ETC_MINB) exp_gate_up_tc(ExpATcP p)
{
    PDL_START();
    __shared__ __align__(16) uint32_t sw[4 * 25 * 64]; // 16 rows of the widest format (6-bit: 25 words)
    __shared__ __align__(16) uint32_t sb[4 * etc::kGU_BWORDS];
    __shared__ int grp[5];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e], tok = k >> 3;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[e]);
    const RecLayout L = rec_layout(f);
    int list[4];
    const int cnt = tr::isTrellis(f) ? etc::pair_group(p.idx, k, gridDim.y, e, list, grp) : 1;
    if (cnt == 0)
        return;
    if (f == tr::kTRELLIS)
        etc::gu_body<4>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS2)
        etc::gu_body<2>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS6)
        etc::gu_body<6>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS3)
        etc::gu_body<3>(p, base, L, list, cnt, sw, sb);
    else
    {
        float* act = reinterpret_cast<float*>(sw);
        for (int i = threadIdx.x; i < 2048; i += 128)
            act[i] = __half2float(p.x[tok * 2048 + i]);
        __syncthreads();
        exp_tc_plain(f, base + L.guv, base + L.gus, blockIdx.x * 16 + 4 * (threadIdx.x >> 5), 4, act, 2048, k,
            threadIdx.x & 31, p.gu, nullptr);
    }
}

// down on the tensor cores: grid (64, 8 rows), 128 threads (4 warps: 2 tiles of 16 rows x 2 state parts).
KERNEL void __launch_bounds__(128, ETC_MINB) exp_down_tc(ExpBTcP p)
{
    PDL_START();
    __shared__ __align__(16) uint32_t sw[8 * 25 * 16]; // 32 rows of the widest format
    __shared__ __align__(16) uint32_t sb[4 * etc::kDN_BWORDS];
    __shared__ int grp[5];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[e]);
    const RecLayout L = rec_layout(f);
    int list[4];
    const int cnt = tr::isTrellis(f) ? etc::pair_group(p.idx, k, gridDim.y, e, list, grp) : 1;
    if (cnt == 0)
        return;
    if (f == tr::kTRELLIS)
        etc::dn_body<4>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS2)
        etc::dn_body<2>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS6)
        etc::dn_body<6>(p, base, L, list, cnt, sw, sb);
    else if (f == tr::kTRELLIS3)
        etc::dn_body<3>(p, base, L, list, cnt, sw, sb);
    else
    {
        float* a = reinterpret_cast<float*>(sw);
        for (int i = threadIdx.x; i < 512; i += 128)
            a[i] = p.act[k * 512 + i];
        __syncthreads();
        exp_tc_plain(f, base + L.dnv, base + L.dns, blockIdx.x * 32 + 8 * (threadIdx.x >> 5), 8, a, 512, k,
            threadIdx.x & 31, nullptr, p.y);
    }
}
