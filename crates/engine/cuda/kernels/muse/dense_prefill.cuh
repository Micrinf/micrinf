// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Prefill products of 65..128 rows (matrices with n >= 4096): a block of 8 warps takes 64 weight rows x up to 128 rows of
// the pass. Each 32-row group's segment is decoded once per 128 rows, a quarter of its code words by each of the 4 warps
// that use it, into a shared tile; the rows' INT8 values of the segment are staged in shared memory with cp.async and the
// next segment's words are loaded during the products. Warp (row group r, token group t) computes 32 weight rows x 32 rows
// with mma.m16n8k32 in the 16-byte fragment order. The int sums of a piece are exact and the float steps are applied as
// in every other path, so a row's result has the same bits. FM matrices decode their quarters with fm_quarter.
#pragma once

// a quarter (words 8q .. 8q+7) of a row's segment into the tile (row = lane)
template <int NB, int Q>
__device__ __forceinline__ void decode_quarter(const uint32_t* w, uint32_t* tile, int lane) {
#pragma unroll
    for (int t = 32 * Q; t < 32 * Q + 32; t += 4) tile[lane * 32 + ((t / 4) ^ lane)] = Fmt<NB>::codes(w, t);
}

// double-buffered A and B tiles (48 KB). B tile: 128 rows x 128 bytes, 16-byte chunk c of row r at r * 8 + (c ^ (r & 7)).
// The kernel's MINB (2 for NW 16: <= 128 registers, 2 blocks per SM) is its launch bound, set by the entry point.
template <int NB, typename O, bool DIR = false>
__device__ __forceinline__ void dense_tile(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW, NT = 4;
    __shared__ __align__(16) uint32_t As[2][2][32 * 32];  // [buffer][row group][row * 32 + word]
    __shared__ __align__(16) uint4 Bs[2][128 * 8];        // [buffer][token * 8 + chunk]
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, ldS = p.ld, mvalid = p.rows;
    const int8_t* __restrict__ xq = p.xq;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3;
    const int rgi = warp >> 2, tgi = warp & 3, rg = blockIdx.x * 2 + rgi;
    const int segs = k / 128;
    const bool active = tgi * 32 < mvalid;  // (token groups past the valid rows only decode)
    const int bchunks = ((mvalid + 7) & ~7) * 8;  // 16-byte chunks of the valid rows (rounded to n8 tiles)
    auto stage_b = [&](int g, int buf) {
        for (int i = threadIdx.x; i < bchunks; i += 256) {
            const int r = i >> 3, c = i & 7;
            cp_async16(&Bs[buf][r * 8 + (c ^ (r & 7))], xq + (size_t)r * k + g * 128 + c * 16);
        }
        cp_async_commit();
    };
    int c[2][NT][4];
    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) { c[mt][nt][j] = 0; acc[mt][nt][j] = 0.0f; }
    uint32_t w[NW];
    if constexpr (fm_format<NB>()) fm_load<NB>(W + ((size_t)rg * segs * NW) * 32, lane, w);   // FM: the lane's own words
    else {
        const uint32_t* src = W + ((size_t)rg * segs * NW) * 32 + lane;
#pragma unroll
        for (int i = 0; i < NW; i++) w[i] = __ldcs(src + i * 32);
    }
    // A offsets precomputed: (tig*8 + e) ^ r = ((tig*8) ^ (r & 24)) + (e ^ gq) for e < 8, and e odd = (e - 1) ^ gq ^ 1, so 4
    // row bases and 4 xor terms give every A address
    int rb[2][2], xe[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) { const int rw = mt * 16 + gq + rr * 8; rb[mt][rr] = rw * 32 + ((tig * 8) ^ (rw & 24)); }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int kq = 0; kq < 2; kq++) xe[h][kq] = (h * 4 + kq * 2) ^ gq;
    stage_b(0, 0);
    for (int g = 0; g < segs; g++) {
        const int buf = g & 1;
        uint32_t* tile = As[buf][rgi];
        if constexpr (fm_format<NB>()) {   // FM: warp tgi decodes row set tgi
            switch (tgi) {
                case 0: fm_quarter<NB, 0, DIR>(w, tile, lane); break;
                case 1: fm_quarter<NB, 1, DIR>(w, tile, lane); break;
                case 2: fm_quarter<NB, 2, DIR>(w, tile, lane); break;
                default: fm_quarter<NB, 3, DIR>(w, tile, lane); break;
            }
        } else {
            switch (tgi) {
                case 0: decode_quarter<NB, 0>(w, tile, lane); break;
                case 1: decode_quarter<NB, 1>(w, tile, lane); break;
                case 2: decode_quarter<NB, 2>(w, tile, lane); break;
                default: decode_quarter<NB, 3>(w, tile, lane); break;
            }
        }
        cp_async_wait_all();
        __syncthreads();
        if (g + 1 < segs) {
            stage_b(g + 1, buf ^ 1);
            if constexpr (fm_format<NB>()) fm_load<NB>(W + ((size_t)(rg * segs + g + 1) * NW) * 32, lane, w);
            else {
                const uint32_t* src = W + ((size_t)(rg * segs + g + 1) * NW) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NW; i++) w[i] = __ldcs(src + i * 32);
            }
        }
        if (active) {
            const uint4* B = Bs[buf];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 xv[NT];
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const int r = tgi * 32 + nt * 8 + gq;
                    xv[nt] = B[r * 8 + ((tig * 2 + half) ^ (r & 7))];
                }
#pragma unroll
                for (int kh = 0; kh < 2; kh++) {
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) {
                        const int x0 = xe[half][kh], x1 = x0 ^ 1;
                        const uint32_t a[4] = {tile[rb[mt][0] + x0], tile[rb[mt][1] + x0], tile[rb[mt][0] + x1], tile[rb[mt][1] + x1]};
#pragma unroll
                        for (int nt = 0; nt < NT; nt++) mma_s8(c[mt][nt], a, kh ? xv[nt].z : xv[nt].x, kh ? xv[nt].w : xv[nt].y);
                    }
                }
            }
            if ((g + 1) % PIECE == 0 || g + 1 == segs) {
                const int pc = g / PIECE;
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const int tok = tgi * 32 + nt * 8 + tig * 2 + (j & 1);
                            acc[mt][nt][j] = fmaf((float)c[mt][nt][j], p.steps[pc * ldS + tok], acc[mt][nt][j]);
                            c[mt][nt][j] = 0;
                        }
            }
        }
    }
    if (!active) return;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int row = rg * 32 + mt * 16 + gq + (j >= 2 ? 8 : 0), tok = tgi * 32 + nt * 8 + tig * 2 + (j & 1);
                if (tok < mvalid) put(out + (size_t)tok * n + row, acc[mt][nt][j] * p.scale[row] * (1.0f / 32.0f));
            }
}

// one-piece matrices (gate, up: k = 6656) with many row groups: <= 32 KB of shared memory, 3 blocks per SM. The same
// products and bits as dense_tile, with single-buffered A and B tiles and the packed words of the next two segments staged
// by cp.async (no word registers live across the products). Per segment: decode A(g) from the staged words -> wait ->
// barrier -> stage W(g+2) -> products -> barrier -> stage B(g+1). ROWSET (FM): a warp reads only its row set's words.
template <int NB, typename O, bool ROWSET = false, bool DIR = false>
__device__ __forceinline__ void dense_tile3(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW, NT = 4;
    __shared__ __align__(16) uint32_t As[2][32 * 32];        // [row group][row * 32 + word]
    __shared__ __align__(16) uint4 Bs[128 * 8];               // [token * 8 + chunk]
    __shared__ __align__(16) uint32_t Ws[2][2][NW * 32];      // [buffer][row group][word * 32 + row]
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, mvalid = p.rows;
    const int8_t* __restrict__ xq = p.xq;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3;
    const int rgi = warp >> 2, tgi = warp & 3, rg = blockIdx.x * 2 + rgi;
    const int segs = k / 128;
    const bool active = tgi * 32 < mvalid;
    const int bchunks = ((mvalid + 7) & ~7) * 8;
    auto stage_b = [&](int g) {
        for (int i = threadIdx.x; i < bchunks; i += 256) {
            const int r = i >> 3, c = i & 7;
            cp_async16(&Bs[r * 8 + (c ^ (r & 7))], xq + (size_t)r * k + g * 128 + c * 16);
        }
        cp_async_commit();
    };
    // the 2 row groups' words of segment g: 2 x NW x 32 words, contiguous per row group in the layout
    auto stage_w = [&](int g, int buf) {
        constexpr int chunks = NW * 32 / 4;  // 16-byte chunks per row group
        for (int i = threadIdx.x; i < 2 * chunks; i += 256) {
            const int q = i / chunks, c = i - q * chunks;
            cp_async16(&Ws[buf][q][c * 4], W + ((size_t)((blockIdx.x * 2 + q) * segs + g) * NW) * 32 + c * 4);
        }
        cp_async_commit();
    };
    int c[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) c[mt][nt][j] = 0;
    stage_w(0, 0);
    if (1 < segs) stage_w(1, 1);
    stage_b(0);
    cp_async_wait_all();
    __syncthreads();
    for (int g = 0; g < segs; g++) {
        const int buf = g & 1;
        uint32_t* tile = As[rgi];
        {
            uint32_t w[NW];
            const uint32_t* ws = Ws[buf][rgi];
            if constexpr (fm_format<NB>() && ROWSET) {
                switch (tgi) {
                    case 0: fm_load_sel<NB, 0, false>(ws, lane, w); fm_quarter<NB, 0, DIR>(w, tile, lane); break;
                    case 1: fm_load_sel<NB, 1, false>(ws, lane, w); fm_quarter<NB, 1, DIR>(w, tile, lane); break;
                    case 2: fm_load_sel<NB, 2, false>(ws, lane, w); fm_quarter<NB, 2, DIR>(w, tile, lane); break;
                    default: fm_load_sel<NB, 3, false>(ws, lane, w); fm_quarter<NB, 3, DIR>(w, tile, lane); break;
                }
            } else if constexpr (fm_format<NB>()) {   // FM: the lane's own words of the staged block, warp tgi decodes row set tgi
                fm_load_plain<NB>(ws, lane, w);
                switch (tgi) {
                    case 0: fm_quarter<NB, 0, DIR>(w, tile, lane); break;
                    case 1: fm_quarter<NB, 1, DIR>(w, tile, lane); break;
                    case 2: fm_quarter<NB, 2, DIR>(w, tile, lane); break;
                    default: fm_quarter<NB, 3, DIR>(w, tile, lane); break;
                }
            } else {
#pragma unroll
                for (int i = 0; i < NW; i++) w[i] = ws[i * 32 + lane];
                switch (tgi) {
                    case 0: decode_quarter<NB, 0>(w, tile, lane); break;
                    case 1: decode_quarter<NB, 1>(w, tile, lane); break;
                    case 2: decode_quarter<NB, 2>(w, tile, lane); break;
                    default: decode_quarter<NB, 3>(w, tile, lane); break;
                }
            }
        }
        cp_async_wait_all();
        __syncthreads();
        if (g + 2 < segs) stage_w(g + 2, buf);
        if (active) {
#pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 xv[NT];
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const int r = tgi * 32 + nt * 8 + gq;
                    xv[nt] = Bs[r * 8 + ((tig * 2 + half) ^ (r & 7))];
                }
#pragma unroll
                for (int kh = 0; kh < 2; kh++) {
                    const int c0 = tig * 8 + half * 4 + kh * 2, c1 = c0 + 1;
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) {
                        const int r0 = mt * 16 + gq, r1 = r0 + 8;
                        const uint32_t a[4] = {tile[r0 * 32 + (c0 ^ r0)], tile[r1 * 32 + (c0 ^ r1)], tile[r0 * 32 + (c1 ^ r0)], tile[r1 * 32 + (c1 ^ r1)]};
#pragma unroll
                        for (int nt = 0; nt < NT; nt++) mma_s8(c[mt][nt], a, kh ? xv[nt].z : xv[nt].x, kh ? xv[nt].w : xv[nt].y);
                    }
                }
            }
        }
        __syncthreads();
        if (g + 1 < segs) stage_b(g + 1);
    }
    if (!active) return;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int row = rg * 32 + mt * 16 + gq + (j >= 2 ? 8 : 0), tok = tgi * 32 + nt * 8 + tig * 2 + (j & 1);
                const float v = fmaf((float)c[mt][nt][j], p.steps[tok], 0.0f);
                if (tok < mvalid) put(out + (size_t)tok * n + row, v * p.scale[row] * (1.0f / 32.0f));
            }
}
