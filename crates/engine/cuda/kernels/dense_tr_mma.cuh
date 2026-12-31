// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Trellis-coded dense projections (mul1, rows4; see dense_tr.cuh) on the matrix units: y = W x for R = 1, 2, 3, 4, 8,
// 16, 32 or 64 input rows, every mode of qmvt but HUP (input staging in tr_prerot_pairs, epilogue qmv_epi).
//
//   qmvt_mma_r<R>   a block of 4 warps per 32 rows. K steps of 128 columns: kSps = min(8, segments) segments and
//                   128 / kSps states of each, so the kSps lanes of a row read kSps consecutive words of the rows4
//                   layout (one 32-byte sector); each lane decodes its (row, segment) tasks into a shared FP16 tile,
//                   the next step's words already in registers (fetched before the current step's MMA). The 4 warps
//                   take one k32 chunk of the step each (mma.m16n8k16, FP16 inputs, FP32 accumulation; the rotated
//                   rows x' of tr_prerot_pairs as B fragments straight from global memory), their sums are added in
//                   warp order at the end.
//
// Per output the arithmetic does not depend on R (the same MMA sequence and the same warp order for every input row),
// so an R-row pass gives every row exactly the one-row result (speculative verify against decode).
#pragma once

namespace trm
{
constexpr int kRows = 32;   // rows per block
constexpr int kThreads = 128;
constexpr int kStep = 128;  // columns per K step

// tile chunk (8 FP16 weights) c of row r at r * 16 + (c ^ f(r)), f(r) = (r & 1) << 2 | (r >> 1 & 3): the 8 lanes of a
// 16-byte phase (decode stores: 8 rows of one chunk; fragment loads: 2 rows x 4 chunks) hit 8 different bank groups
__device__ __forceinline__ int chunk(int r, int c)
{
    return r * 16 + (c ^ (((r & 1) << 2) | ((r >> 1) & 3)));
}

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The step's columns: local column i of step j is segment (j / per) kSps + i / spt, state (j % per) spt + i % spt
// (spt = 128 / kSps, per = 128 / spt); x' element e sits at half 2 (pr + 4 (pr / 64)) + (e & 1), pr = e / 2
// (tr_rotate_to: 68 pairs per segment).
template <int kSps>
__device__ __forceinline__ int xcol(int step, int i)
{
    constexpr int spt = kStep / kSps, per = kStep / spt;
    const int e = ((step / per) * kSps + i / spt) * kStep + (step % per) * spt + i % spt;
    const int pr = e >> 1;
    return 2 * (pr + 4 * (pr >> 6));
}

// qmv_epi of input rows c0 .. c0 + CH - 1 of one 4-row group (the row pointers and side inputs offset)
template <int CH>
__device__ __forceinline__ void epilogue_chunk(const QmvP& p, const float* out, int rg, int g, int c0)
{
    float a4[CH][4];
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
    {
        rows[r] = rg * 4 + r;
#pragma unroll
        for (int q = 0; q < CH; ++q)
            a4[q][r] = out[(c0 + q) * kRows + g * 4 + r];
    }
    QmvP pc = p;
    pc.y = p.y + (size_t)c0 * p.yrs;
    pc.inj = p.inj + c0 * 4;
    pc.hx = p.hx + (size_t)c0 * p.ers;
    switch (p.tmode)
    {
    case M_SWIGLU:
    case M_PLAIN:
    case M_DIRECT: qmv_epi<M_PLAIN, CH>(pc, a4, rows, rg, p.N / 4); break;
    case M_ADDE: qmv_epi<M_ADDE, CH>(pc, a4, rows, rg, p.N / 4); break;
    default: qmv_epi<M_INJECT, CH>(pc, a4, rows, rg, p.N / 4); break; // INJECT, INJECT_D, DOUT, PRE
    }
}
// the epilogue of qmvt (qmv_epi by mode class) for R input rows of group rg (g: its index in the block), 8 at a time
// above 16 rows
template <int R>
__device__ __forceinline__ void epilogue(const QmvP& p, const float* out, int rg, int g)
{
    if constexpr (R <= 16)
        epilogue_chunk<R>(p, out, rg, g, 0);
    else
#pragma unroll 1
        for (int c0 = 0; c0 < R; c0 += 8)
            epilogue_chunk<8>(p, out, rg, g, c0);
}

template <int R, int N, int kSps>
__device__ __forceinline__ void qmvt_mma_body(const QmvP& p, uint4* tile, float* red)
{
    constexpr int NT = (R + 7) / 8, spt = kStep / kSps, per = kStep / spt;
    constexpr int kTasks = (kRows * kSps + kThreads - 1) / kThreads;
    const int K = p.K, segments = K >> 7, steps = K / kStep, qs = K / 2 + K / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tig = lane & 3;
    const int row0 = blockIdx.x * kRows;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(p.w);
    const half* xr = p.xr;
    tr::TbStates<N, spt> st[kTasks];
    auto fetch = [&](int step) {
#pragma unroll
        for (int k = 0; k < kTasks; ++k)
        {
            const int task = tid + kThreads * k, q = task % kSps, n = task / kSps;
            if (n < kRows)
                st[k].fetch(words + tr::trellisWord(row0 + n, 0, (step / per) * kSps + q, N / 32, segments), segments,
                    (step % per) * spt);
        }
    };
    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[mt][nt][j] = 0.0F;
    fetch(0);
    for (int step = 0; step < steps; ++step)
    {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTasks; ++k)
        {
            const int task = tid + kThreads * k, q = task % kSps, n = task / kSps;
            if (n < kRows)
            {
                uint4 out[spt / 8];
                st[k].template decode<false>((step % per) * spt, reinterpret_cast<half*>(out));
#pragma unroll
                for (int c = 0; c < spt / 8; ++c)
                    tile[chunk(n, q * (spt / 8) + c)] = out[c];
            }
        }
        if (step + 1 < steps)
            fetch(step + 1);
        __syncthreads();
        // warp `warp` takes the step's k32 chunk `warp`: lane (gq, tig) holds local columns 32 warp + 8 tig .. + 7; the
        // MMA's k slots 2 tig (+1) / 2 tig + 8 (+9) take columns 8 tig + 0, 1 / 2, 3 in the first MMA and 4, 5 / 6, 7 in
        // the second, on both sides (A from the tile, B from x'): the sum covers every column once.
        const int xo = xcol<kSps>(step, 32 * warp + 8 * tig);
        uint4 a[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
        {
            a[mt][0] = tile[chunk(mt * 16 + gq, 4 * warp + tig)];
            a[mt][1] = tile[chunk(mt * 16 + gq + 8, 4 * warp + tig)];
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
        {
            const int tok = min(nt * 8 + gq, R - 1);
            const uint4 b = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)tok * qs * 2 + xo));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
            {
                mma16816(acc[mt][nt], a[mt][0].x, a[mt][1].x, a[mt][0].y, a[mt][1].y, b.x, b.y);
                mma16816(acc[mt][nt], a[mt][0].z, a[mt][1].z, a[mt][0].w, a[mt][1].w, b.z, b.w);
            }
        }
    }
    // the warps' sums added in warp order into red [2][NT][4][32 lanes] (one warp at a time), then scaled into
    // out [R][32 rows]
#pragma unroll 1
    for (int w = 0; w < 4; ++w)
    {
        __syncthreads();
        if (warp == w)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float& r = red[((mt * NT + nt) * 4 + j) * 32 + lane];
                        r = w == 0 ? acc[mt][nt][j] : r + acc[mt][nt][j];
                    }
    }
    __syncthreads();
    float* out = red + 2 * NT * 4 * 32;
    const float* sc = reinterpret_cast<const float*>(p.s);
    const float norm = sqrtf(float(K));
    if (warp == 0)
    {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int row = mt * 16 + gq + (j >= 2 ? 8 : 0), tok = nt * 8 + tig * 2 + (j & 1);
                    if (tok < R)
                        out[tok * kRows + row] = red[((mt * NT + nt) * 4 + j) * 32 + lane] * (sc[row0 + row] * norm);
                }
    }
    __syncthreads();
    if (tid < kRows / 4)
        epilogue<R>(p, out, blockIdx.x * (kRows / 4) + tid, tid);
}

template <int R, int N>
__device__ __forceinline__ void qmvt_mma_k(const QmvP& p, uint4* tile, float* red)
{
    switch (p.K >> 7)
    {
    case 2: qmvt_mma_body<R, N, 2>(p, tile, red); break;
    case 4: qmvt_mma_body<R, N, 4>(p, tile, red); break;
    default: qmvt_mma_body<R, N, 8>(p, tile, red); break;
    }
}

template <int R>
__device__ __forceinline__ void qmvt_mma(const QmvP& p)
{
    __shared__ uint4 tile[kRows * 16];                           // 8 KB: the step's weights
    __shared__ float red[2 * ((R + 7) / 8) * 4 * 32 + R * kRows]; // the warps' sums, then the scaled rows
    PDL_START();
    switch (p.tn)
    {
    case 384: qmvt_mma_k<R, 384>(p, tile, red); break;
    case 512: qmvt_mma_k<R, 512>(p, tile, red); break;
    case 640: qmvt_mma_k<R, 640>(p, tile, red); break;
    case 768: qmvt_mma_k<R, 768>(p, tile, red); break;
    case 896: qmvt_mma_k<R, 896>(p, tile, red); break;
    default: qmvt_mma_k<R, 1024>(p, tile, red); break;
    }
}
} // namespace trm

// grid N / 32 blocks of 128 threads; p.xr: R rotated rows (tr_prerot_pairs). Preconditions (the host checks them:
// ops/dense.rs tr_mma_rows): rows4 codes (not rows1), N % 32 == 0, K a power of two in 256 ..= 8192, p.tn one of 384,
// 512, 640, 768, 896, 1024 (mul1); p.tmode not HUP.
#define QMVT_MMA(R)                                                                                                    \
    KERNEL void __launch_bounds__(128) qmvt_mma_r##R(QmvP p)                                                           \
    {                                                                                                                  \
        trm::qmvt_mma<R>(p);                                                                                           \
    }
QMVT_MMA(1)
QMVT_MMA(2)
QMVT_MMA(3)
QMVT_MMA(4)
QMVT_MMA(8)
QMVT_MMA(16)
QMVT_MMA(32)
QMVT_MMA(64)
