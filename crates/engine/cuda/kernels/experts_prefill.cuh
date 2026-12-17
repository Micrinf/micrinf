// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Chunked prefill, routed experts (see dense_prefill.cuh): router, group plan, grouped expert GEMM, combine.
#pragma once
#include <mma.h>

// ------------------------------------------------------------------------------------------------- MoE
// router softmax + top 8 per row (router_topk with the row from blockIdx.x; logits row stride 260)
struct PfRouterP
{
    const half* logits;
    int* idx;
    float* w;
};
KERNEL void __launch_bounds__(256) pf_router_topk(PfRouterP p)
{
    PDL_START();
    __shared__ float red[33];
    __shared__ float cv[64];
    __shared__ int ci[64];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float l = __half2float(p.logits[(size_t)r * 260 + tid]);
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
            p.idx[r * 8 + k] = topi[k];
            // fp16 weight as in decode, kept as float for the GEMM epilogue
            p.w[r * 8 + k] = __half2float(__float2half(topv[k] / sum));
        }
    }
}

// trellis input rotation of every row: grid (S), 256 threads
KERNEL void __launch_bounds__(256) pf_had(HadP p)
{
    PDL_START();
    __shared__ float scratch[2048];
    const int t = threadIdx.x;
    const size_t r = blockIdx.x;
    float v[8];
    uint4 packed = *reinterpret_cast<const uint4*>(p.x + r * 2048 + t * 8);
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
    *reinterpret_cast<uint4*>(p.xr + r * 2048 + t * 8) = result;
}

// group plan of the S * 8 (row, expert) pairs: counts, offsets / tile offsets (tile = kM pairs), pairs sorted by expert
struct PfPlanP
{
    const int* idx;   // [pairs]
    int* counts;      // [256]
    int* cursor;      // [256]
    int* offsets;     // [257]
    int* tiles;       // [257]
    int* sorted;      // [pairs]
    int pairs;
    int tile;
};
KERNEL void __launch_bounds__(256) pf_plan_count(PfPlanP p)
{
    PDL_START();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.pairs)
        atomicAdd(&p.counts[p.idx[i]], 1);
}
KERNEL void __launch_bounds__(32) pf_plan_scan(PfPlanP p)
{
    PDL_START();
    if (threadIdx.x != 0)
        return;
    int off = 0, tiles = 0;
    for (int e = 0; e < 256; ++e)
    {
        p.offsets[e] = off;
        p.cursor[e] = off;
        p.tiles[e] = tiles;
        off += p.counts[e];
        tiles += (p.counts[e] + p.tile - 1) / p.tile;
        p.counts[e] = 0; // ready for the next plan
    }
    p.offsets[256] = off;
    p.tiles[256] = tiles;
}
// tile table for another tile size from the offsets (same sorted pairs)
KERNEL void __launch_bounds__(32) pf_plan_tiles(PfPlanP p)
{
    PDL_START();
    if (threadIdx.x != 0)
        return;
    int tiles = 0;
    for (int e = 0; e < 256; ++e)
    {
        p.tiles[e] = tiles;
        tiles += (p.offsets[e + 1] - p.offsets[e] + p.tile - 1) / p.tile;
    }
    p.tiles[256] = tiles;
}
KERNEL void __launch_bounds__(256) pf_plan_scatter(PfPlanP p)
{
    PDL_START();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.pairs)
        p.sorted[atomicAdd(&p.cursor[p.idx[i]], 1)] = i;
}

// routed-expert activation of every pair (exp_act per pair, fp16 output for the grouped down GEMM): grid (pairs)
struct PfActP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* gu;
    half* act;
};
KERNEL void __launch_bounds__(256) pf_exp_act(PfActP p)
{
    PDL_START();
    __shared__ float a[512];
    const size_t k = blockIdx.x;
    const int e = p.idx[k], f = p.fmt[e];
    if (p.rec[e] == 0)
        return; // expert not in this round (offload prefill rounds)
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[e]);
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
        p.act[k * 512 + i] = __float2half(a[i] * nrm);
}

// Grouped routed-expert GEMM (from the Micrinf authors' own offload-MoE kernels): one block = one expert's tile of up
// to kM pairs x 128 output rows; weight tiles of every record format dequantized into shared memory (trellis decoded),
// WMMA FP16 with f32 accumulation, double-buffered K steps of 64. Gate/up: X = the pair's token row (rotated for
// trellis records), out gu f32 [pairs][1024]. Down: X = act [pairs][512], out y fp16 [pairs][2048] = W act * w.
constexpr int GT_K = 64;
constexpr int GT_LD = GT_K + 8;
constexpr int GT_THREADS = 128;

// fmt2 tail-biting rows of N bits per segment: thread t decodes the 32 states offset .. offset + 31 of row t / 2
// (offset = k0 % 128 + (t % 2) 32). Their windows start at bit offset (offset / 32) N / 4 of the segment
// (a multiple of 16 for N a multiple of 64, of 8 for N = 160), so the in-word shift S is 0 or 16 (0, 8, 16 or 24 for
// N = 160; a template argument: the bit positions stay compile-time constants); the words wrap modulo N / 32.
// Codebook mul1, or 3INST when INST.
template <int N, int S, bool INST>
__device__ __forceinline__ void gt_load_trellis_tb(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    const int t = threadIdx.x % GT_THREADS;
    constexpr int kWords = N / 32;
    constexpr int kTileWords = (S + tr::tbPos<N>(31)) / 32 + 2;
    const int n = t / 2, segments = cols / 128, offset = k0 % 128 + (t % 2) * 32;
    const long long row = row0 + n;
    const int first = (offset / 32) * (N / 4) / 32;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(values) + tr::trellisWord(int(row), 0, k0 / 128, kWords, segments);
    uint32_t word[kTileWords];
#pragma unroll
    for (int i = 0; i < kTileWords; ++i)
    {
        int wi = first + i;
        wi = wi >= kWords ? wi - kWords : wi;
        word[i] = __ldg(w + wi * 4 * segments);
    }
    half2 out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int b0 = S + tr::tbPos<N>(2 * j), b1 = S + tr::tbPos<N>(2 * j + 1);
        uint32_t s0 = __funnelshift_r(word[b0 / 32], word[b0 / 32 + 1], b0 % 32) & 0xffffu;
        uint32_t s1 = __funnelshift_r(word[b1 / 32], word[b1 / 32 + 1], b1 % 32) & 0xffffu;
        out[j] = tr::cbPair<INST, N>(s0, s1);
    }
    uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + (t % 2) * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j] = *reinterpret_cast<const uint4*>(&out[4 * j]);
}
// as calls (register budget of the grouped GEMMs, as the 3- / 2-bit loaders), one per (N, S, codebook)
template <int N, int S, bool INST>
__device__ __noinline__ void gt_load_trellis_tb_call(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    gt_load_trellis_tb<N, S, INST>(values, row0, k0, cols, tile);
}
template <int N, bool INST = false>
__device__ __forceinline__ void gt_load_trellis_tb_any(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    const int offset = k0 % 128 + (threadIdx.x % GT_THREADS % 2) * 32;
    const int sh = ((offset / 32) * (N / 4)) % 32; // in-word shift of the first window: N / 4 bits per 32 states
    if constexpr ((N / 4) % 16 == 0)               // 0 or 16
    {
        if (sh == 0)
            gt_load_trellis_tb_call<N, 0, INST>(values, row0, k0, cols, tile);
        else
            gt_load_trellis_tb_call<N, 16, INST>(values, row0, k0, cols, tile);
    }
    else // N = 160: N / 4 = 40, the shift is 0, 8, 16 or 24
    {
        if (sh == 0)
            gt_load_trellis_tb_call<N, 0, INST>(values, row0, k0, cols, tile);
        else if (sh == 8)
            gt_load_trellis_tb_call<N, 8, INST>(values, row0, k0, cols, tile);
        else if (sh == 16)
            gt_load_trellis_tb_call<N, 16, INST>(values, row0, k0, cols, tile);
        else
            gt_load_trellis_tb_call<N, 24, INST>(values, row0, k0, cols, tile);
    }
}
// fmt2 part of rate code c: 3INST (inst: codes <= the store's c_inst3_max) or mul1
__device__ __forceinline__ void gt_load_trellis_tb_c(int c, bool inst, const uint8_t* values, int row0, int k0, int cols,
    half* tile)
{
    if (inst)
    {
        switch (c)
        {
        case 0: gt_load_trellis_tb_any<192, true>(values, row0, k0, cols, tile); break;
        case 1: gt_load_trellis_tb_any<256, true>(values, row0, k0, cols, tile); break;
        case 2: gt_load_trellis_tb_any<320, true>(values, row0, k0, cols, tile); break;
        case 3: gt_load_trellis_tb_any<384, true>(values, row0, k0, cols, tile); break;
        case 4: gt_load_trellis_tb_any<448, true>(values, row0, k0, cols, tile); break;
        case 5: gt_load_trellis_tb_any<512, true>(values, row0, k0, cols, tile); break;
        case 6: gt_load_trellis_tb_any<640, true>(values, row0, k0, cols, tile); break;
        case 7: gt_load_trellis_tb_any<768, true>(values, row0, k0, cols, tile); break;
        case 8: gt_load_trellis_tb_any<896, true>(values, row0, k0, cols, tile); break;
        case 9: gt_load_trellis_tb_any<1024, true>(values, row0, k0, cols, tile); break;
        case 10: gt_load_trellis_tb_any<128, true>(values, row0, k0, cols, tile); break;
        default: gt_load_trellis_tb_any<160, true>(values, row0, k0, cols, tile); break;
        }
        return;
    }
    switch (c)
    {
    case 0: gt_load_trellis_tb_any<192>(values, row0, k0, cols, tile); break;
    case 1: gt_load_trellis_tb_any<256>(values, row0, k0, cols, tile); break;
    case 2: gt_load_trellis_tb_any<320>(values, row0, k0, cols, tile); break;
    case 3: gt_load_trellis_tb_any<384>(values, row0, k0, cols, tile); break;
    case 4: gt_load_trellis_tb_any<448>(values, row0, k0, cols, tile); break;
    case 5: gt_load_trellis_tb_any<512>(values, row0, k0, cols, tile); break;
    case 6: gt_load_trellis_tb_any<640>(values, row0, k0, cols, tile); break;
    case 7: gt_load_trellis_tb_any<768>(values, row0, k0, cols, tile); break;
    case 8: gt_load_trellis_tb_any<896>(values, row0, k0, cols, tile); break;
    case 9: gt_load_trellis_tb_any<1024>(values, row0, k0, cols, tile); break;
    case 10: gt_load_trellis_tb_any<128>(values, row0, k0, cols, tile); break;
    default: gt_load_trellis_tb_any<160>(values, row0, k0, cols, tile); break;
    }
}

// Weight tile (128 rows x GT_K) of a grouped GEMM step into shared memory; trellis rows unscaled (the row scale is
// applied to the GEMM output).
__device__ __forceinline__ void gt_load_weight(int format, const uint8_t* values, const uint8_t* scales, int row0, int k0,
    int cols, half* tile)
{
    const int t = threadIdx.x % GT_THREADS;
    if (tr::isTB(format))
        gt_load_trellis_tb_c(tr::tbCode(format), tr::isInstPart(format), values, row0, k0, cols, tile);
    else
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int idx = t + GT_THREADS * i, n = idx / 8, part = idx % 8;
            *reinterpret_cast<uint4*>(tile + n * GT_LD + part * 8) = __ldg(
                reinterpret_cast<const uint4*>(values + ((long long)(row0 + n) * cols + k0 + part * 8) * (long long)sizeof(half)));
        }
    }
}

struct PfGroupedP
{
    const uint64_t* rec;
    const int* fmt;
    const half* x;      // gate/up: token rows [S][2048]; down: act [pairs][512]
    const half* xr;     // gate/up: rotated token rows (trellis records)
    const int* offsets; // [257]
    const int* tiles;   // [257]
    const int* sorted;  // [pairs]
    const float* w;     // down: routing weight per pair
    float* gu;          // gate/up output [pairs][1024]
    half* y;            // down output [pairs][2048]
};
template <bool kDown, int kM>
__device__ __forceinline__ void pf_grouped(const PfGroupedP& p)
{
    using namespace nvcuda;
    constexpr int kRows = 128;
    constexpr int kThreads = kRows * 2;
    constexpr int kWarps = kThreads / 32;
    constexpr int kTileHalves = kM * GT_LD + kRows * GT_LD;
    extern __shared__ __align__(32) uint8_t tileMemory[];
    half* tileBase = reinterpret_cast<half*>(tileMemory);
    float* tileOut = reinterpret_cast<float*>(tileMemory);
    __shared__ int routed[kM];
    const int work = blockIdx.x;
    if (work >= p.tiles[256])
        return;
    int lo = 0, hi = 255;
    while (lo < hi)
    {
        int mid = (lo + hi + 1) / 2;
        if (p.tiles[mid] <= work)
            lo = mid;
        else
            hi = mid - 1;
    }
    const int expert = lo;
    if (p.rec[expert] == 0)
        return; // expert not in this round (offload prefill rounds)
    const int first = p.offsets[expert] + (work - p.tiles[expert]) * kM;
    const int count = min(kM, p.offsets[expert + 1] - first);
    for (int i = threadIdx.x; i < kM; i += kThreads)
        routed[i] = i < count ? p.sorted[first + i] : -1;
    const int format = p.fmt[expert];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[expert]);
    const RecLayout L = rec_layout(format);
    const uint8_t* values = base + (kDown ? L.dnv : L.guv);
    const uint8_t* scales = base + (kDown ? L.dns : L.gus);
    const int cols = kDown ? 512 : 2048;
    const bool trel = tr::isTrellis(format);
    const half* xs = kDown ? p.x : (trel ? p.xr : p.x);
    const int row0 = blockIdx.y * kRows;
    const int warp = threadIdx.x / 32;
    const int half64 = threadIdx.x / GT_THREADS;
    __syncthreads();
    constexpr int kFragM = kM == 16 ? 1 : kM / 32;
    constexpr int kFragN = kM == 16 ? 1 : 2;
    const int warpM = kM == 16 ? 0 : (warp / (kWarps / 2)) * (kM / 2);
    const int warpN = kM == 16 ? warp * 16 : (warp % (kWarps / 2)) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kFragM][kFragN];
#pragma unroll
    for (int i = 0; i < kFragM; ++i)
#pragma unroll
        for (int j = 0; j < kFragN; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);
    auto loadTiles = [&](int k0, int buffer) {
        half* tileX = tileBase + buffer * kTileHalves;
        for (int v = threadIdx.x; v < kM * 8; v += kThreads)
        {
            int m = v / 8, part = v % 8, rr = routed[m];
            uint4 value = make_uint4(0, 0, 0, 0);
            if (rr >= 0)
            {
                long long rowi = kDown ? rr : rr / 8;
                value = *reinterpret_cast<const uint4*>(xs + rowi * cols + k0 + part * 8);
            }
            *reinterpret_cast<uint4*>(&tileX[m * GT_LD + part * 8]) = value;
        }
        gt_load_weight(tr::partFormat(format, kDown), values, scales, row0 + 64 * half64, k0, cols, tileBase + buffer * kTileHalves + kM * GT_LD + 64 * half64 * GT_LD);
    };
    loadTiles(0, 0);
    __syncthreads();
    for (int k0 = 0, buffer = 0; k0 < cols; k0 += GT_K, buffer ^= 1)
    {

        const half* tileX = tileBase + buffer * kTileHalves;
        const half* tileW = tileX + kM * GT_LD;
#pragma unroll
        for (int kk = 0; kk < GT_K; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[kFragM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[kFragN];
#pragma unroll
            for (int i = 0; i < kFragM; ++i)
                wmma::load_matrix_sync(a[i], &tileX[(warpM + 16 * i) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int j = 0; j < kFragN; ++j)
                wmma::load_matrix_sync(b[j], &tileW[(warpN + 16 * j) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int i = 0; i < kFragM; ++i)
#pragma unroll
                for (int j = 0; j < kFragN; ++j)
                    wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        if (k0 + GT_K < cols)
            loadTiles(k0 + GT_K, buffer ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kFragM; ++i)
#pragma unroll
        for (int j = 0; j < kFragN; ++j)
            wmma::store_matrix_sync(&tileOut[(warpM + 16 * i) * kRows + warpN + 16 * j], acc[i][j], kRows, wmma::mem_row_major);
    __syncthreads();
    const float outScale = trel ? sqrtf(float(cols)) : 1.0f;
    const float* rowScale = reinterpret_cast<const float*>(scales) + row0;
    for (int i = threadIdx.x; i < kM * kRows; i += kThreads)
    {
        int m = i / kRows, n = i % kRows, rr = routed[m];
        if (rr < 0)
            continue;
        const float sc = trel ? outScale * rowScale[n] : 1.0f;
        if (kDown)
            p.y[(size_t)rr * 2048 + row0 + n] = __float2half(__half2float(__float2half(tileOut[i] * sc)) * p.w[rr]);
        else
            p.gu[(size_t)rr * 1024 + row0 + n] = tileOut[i] * sc;
    }
}
#define PF_GROUPED(name, DOWN, M)                                                                                      \
    KERNEL void __launch_bounds__(256, M >= 128 ? 2 : 4) name(PfGroupedP p)                                            \
    {                                                                                                                  \
        PDL_START();                                                                                                   \
        pf_grouped<DOWN, M>(p);                                                                                        \
    }
PF_GROUPED(pf_grouped_gu_16, false, 16)
PF_GROUPED(pf_grouped_gu_32, false, 32)
PF_GROUPED(pf_grouped_gu_64, false, 64)
PF_GROUPED(pf_grouped_gu_128, false, 128)
PF_GROUPED(pf_grouped_dn_16, true, 16)
PF_GROUPED(pf_grouped_dn_32, true, 32)
PF_GROUPED(pf_grouped_dn_64, true, 64)
PF_GROUPED(pf_grouped_dn_128, true, 128)

// end of the MoE block per row: acc = sum_k y[r 8 + k] (already weighted), z = acc + fp16(sigmoid(gate) sh),
// hx += fp16(z inj). gate logit = rl[r][256]. grid (H / 256, S)
struct PfCombineP
{
    const half* y;
    const half* rl;
    const half* sh;
    const half* inj;
    half* hx;
};
// Rows computed elsewhere (CPU experts, host-mapped) into their routed-pair rows of y. grid (n), 256 threads.
struct PfScatterP
{
    const half* src;
    const int* idx;
    half* y;
};
KERNEL void __launch_bounds__(256) pf_scatter_rows(PfScatterP p)
{
    PDL_START();
    const int r = blockIdx.x;
    const uint4* s = reinterpret_cast<const uint4*>(p.src + (size_t)r * PF_H);
    uint4* d = reinterpret_cast<uint4*>(p.y + (size_t)p.idx[r] * PF_H);
    for (int i = threadIdx.x; i < PF_H / 8; i += 256)
        d[i] = s[i];
}

KERNEL void __launch_bounds__(256) pf_combine(PfCombineP p)
{
    PDL_START();
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    half acc = __float2half(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        acc = __hadd(p.y[((size_t)r * 8 + k) * PF_H + c], acc);
    half sg = hsig(p.rl[(size_t)r * 260 + 256]);
    half z = __hadd(acc, __hmul(sg, p.sh[(size_t)r * PF_H + c]));
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        size_t o = (size_t)r * PF_HC + s * PF_H + c;
        p.hx[o] = __hadd(p.hx[o], __hmul(z, p.inj[r * 4 + s]));
    }
}
