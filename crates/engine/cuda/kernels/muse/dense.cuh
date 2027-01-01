// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Products of the staged formats (*x1, 3INST, C8): out[m][r] = scale[r] / 32 * sum_piece step[piece][m] * sum(code * x'),
// INT8 x INT8. 1..4 rows: __dp4a, a lane per weight row; more rows: mma.m16n8k32.s8 in slices of up to 64 rows (padded
// slices write only the valid rows). The int sums of a piece are exact, so a row's result does not depend on the kernel
// or on the row count of the pass. The words of a segment are word-major per 32-row group: [n / 32][segs][NW][32].
#pragma once

// 1..4 rows: a block per 32-row group, WARPS warps split its segments; up to 5 pieces (the draft's fc reads 33280 columns)
template <int NB, int M, int WARPS, typename O>
__device__ __forceinline__ void dense_rows(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW;
    __shared__ int red[5 * WARPS * M * 32];
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, ldS = p.ld;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, rg = blockIdx.x;
    const int segs = k / 128, P = (segs + PIECE - 1) / PIECE;
    for (int pc = 0; pc < P; pc++) {
        int s[M];
#pragma unroll
        for (int m = 0; m < M; m++) s[m] = 0;
        const int gend = min((pc + 1) * PIECE, segs);
        for (int g = pc * PIECE + wp; g < gend; g += WARPS) {
            const uint32_t* src = W + ((size_t)(rg * segs + g) * NW) * 32 + lane;
            uint32_t w[NW];
#pragma unroll
            for (int i = 0; i < NW; i++) w[i] = __ldcs(src + i * 32);
#pragma unroll
            for (int t = 0; t < 128; t += 16) {
                uint32_t c[4];
#pragma unroll
                for (int q = 0; q < 4; q++) c[q] = Fmt<NB>::codes(w, t + 4 * q);
#pragma unroll
                for (int m = 0; m < M; m++) {
                    const int4 xx = __ldg(reinterpret_cast<const int4*>(p.xq + (size_t)m * k + g * 128 + t));
                    s[m] = __dp4a((int)c[0], xx.x, s[m]); s[m] = __dp4a((int)c[1], xx.y, s[m]);
                    s[m] = __dp4a((int)c[2], xx.z, s[m]); s[m] = __dp4a((int)c[3], xx.w, s[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++) red[((pc * WARPS + wp) * M + m) * 32 + lane] = s[m];
    }
    __syncthreads();
    if (wp == 0) {
        const int row = rg * 32 + lane;
#pragma unroll
        for (int m = 0; m < M; m++) {
            float acc = 0.0f;
            for (int pc = 0; pc < P; pc++) {
                int S = 0;
                for (int w = 0; w < WARPS; w++) S += red[((pc * WARPS + w) * M + m) * 32 + lane];
                acc = fmaf((float)S, p.steps[pc * ldS + m], acc);
            }
            put(out + (size_t)m * n + row, acc * p.scale[row] * (1.0f / 32.0f));
        }
    }
}

__device__ __forceinline__ int swz(int row, int col) { return row * 32 + (col ^ (4 * (row & 7) + (row >> 3))); }
// tiles read in the 16-byte fragment order (2..4 n8 tiles): word col of row at row * 32 + (col ^ row); both the stores of a
// lane's row and the fragment reads of a warp hit 32 different banks
template <int NT> __device__ __forceinline__ int tile_at(int row, int col) { return NT >= 2 && NT <= 4 ? row * 32 + (col ^ row) : swz(row, col); }
// dense_mma's tiles: 144-byte rows without xor (row * 36 + col): a lane's row is contiguous and a warp's fragment reads hit
// 32 different banks, with fewer instructions and registers than the xor form
constexpr int ROW144 = 36;
template <int NT, bool R144> __device__ __forceinline__ int tile_word(int row, int col) { return R144 ? row * ROW144 + col : tile_at<NT>(row, col); }
template <bool R144> __device__ __forceinline__ int swz_word(int row, int col) { return R144 ? row * ROW144 + col : swz(row, col); }

// one segment (128 columns) of a warp's 32 weight rows against NT n8 tiles of rows, int sums into c.
// NT = 2..4: a lane's B fragments are its row's 32 consecutive bytes at tig * 32 (two 16-byte loads per n8 tile) and the A
// fragments read the matching words of the tile: word tig * 8 + 2 kc (+1) takes the place of word 8 kc + tig (+4). The
// columns are permuted the same way on both sides, so the exact int sums equal those of the natural order.
// NT = 1 and 8: the natural order (4-byte loads per k32 step).
template <int NT, bool R144 = false>
__device__ __forceinline__ void mma_segment(const uint32_t* tile, const int8_t* __restrict__ xq, int k, int g, int gq, int tig, int (&c)[2][NT][4]) {
    if constexpr (NT >= 2 && NT <= 4) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            uint4 xv[NT];
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                xv[nt] = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)(nt * 8 + gq) * k + g * 128 + tig * 32) + half);
#pragma unroll
            for (int kh = 0; kh < 2; kh++) {
                const int c0 = tig * 8 + half * 4 + kh * 2, c1 = c0 + 1;
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    const int r0 = mt * 16 + gq, r1 = r0 + 8;
                    const uint32_t a[4] = {tile[tile_word<NT, R144>(r0, c0)], tile[tile_word<NT, R144>(r1, c0)], tile[tile_word<NT, R144>(r0, c1)], tile[tile_word<NT, R144>(r1, c1)]};
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) mma_s8(c[mt][nt], a, kh ? xv[nt].z : xv[nt].x, kh ? xv[nt].w : xv[nt].y);
                }
            }
        }
    } else {
#pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            uint32_t b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int8_t* xr = xq + (size_t)(nt * 8 + gq) * k + g * 128 + kc * 32 + tig * 4;
                b[nt][0] = __ldg(reinterpret_cast<const uint32_t*>(xr));
                b[nt][1] = __ldg(reinterpret_cast<const uint32_t*>(xr + 16));
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int r0 = mt * 16 + gq, r1 = r0 + 8, c0 = kc * 8 + tig, c1 = c0 + 4;
                const uint32_t a[4] = {tile[swz_word<R144>(r0, c0)], tile[swz_word<R144>(r1, c0)], tile[swz_word<R144>(r0, c1)], tile[swz_word<R144>(r1, c1)]};
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma_s8(c[mt][nt], a, b[nt][0], b[nt][1]);
            }
        }
    }
}

// 5..64 rows: a warp per 32 weight rows (4 per block); each lane decodes its row's segment once into shared memory
// (144-byte rows), then two 16-row tiles x NT n8 tiles. The next segment's words are loaded before this one is decoded,
// except for f32 outputs (the head: it has the warps already, and the registers cost it 5 %).
template <int NB, int NT, typename O>
__device__ __forceinline__ void dense_mma(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW;
    constexpr bool PF = !std::is_same<O, float>::value;
    __shared__ uint32_t tiles[4][32 * ROW144];
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, ldS = p.ld;
    const int rg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (rg * 32 >= n) return;
    uint32_t* tile = tiles[threadIdx.x >> 5];
    const int lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3;
    const int segs = k / 128;
    float acc[2][NT][4];
    int c[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) { acc[mt][nt][j] = 0.0f; c[mt][nt][j] = 0; }
    uint32_t wn[NW];
    if constexpr (PF) {
        const uint32_t* src = W + ((size_t)rg * segs * NW) * 32 + lane;
#pragma unroll
        for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
    }
    for (int g = 0; g < segs; g++) {
        uint32_t w[NW];
        if constexpr (PF) {
#pragma unroll
            for (int i = 0; i < NW; i++) w[i] = wn[i];
            if (g + 1 < segs) {
                const uint32_t* src = W + ((size_t)(rg * segs + g + 1) * NW) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
            }
        } else {
            const uint32_t* src = W + ((size_t)(rg * segs + g) * NW) * 32 + lane;
#pragma unroll
            for (int i = 0; i < NW; i++) w[i] = __ldcs(src + i * 32);
        }
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 128; t += 4) tile[tile_word<NT, true>(lane, t / 4)] = Fmt<NB>::codes(w, t);
        __syncwarp();
        mma_segment<NT, true>(tile, p.xq, k, g, gq, tig, c);
        if ((g + 1) % PIECE == 0 || g + 1 == segs) {
            const int pc = g / PIECE;
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int tok = nt * 8 + tig * 2 + (j & 1);
                        acc[mt][nt][j] = fmaf((float)c[mt][nt][j], p.steps[pc * ldS + tok], acc[mt][nt][j]);
                        c[mt][nt][j] = 0;
                    }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int row = rg * 32 + mt * 16 + gq + (j >= 2 ? 8 : 0), tok = nt * 8 + tig * 2 + (j & 1);
                if (tok < p.rows) put(out + (size_t)tok * n + row, acc[mt][nt][j] * p.scale[row] * (1.0f / 32.0f));
            }
}

// few weight rows (n < 16384; the draft's big matrices too), up to 16 rows: SW warps (8, or 4 when the grid would not fit
// one wave) share one 32-row group and split its segments; the exact int sums of a piece are joined in shared memory
// (dynamic: SW * 4096 bytes of tiles + SW * 8 NT * 32 ints) before the step is applied
template <int NB, int NT, typename O, int SW>
__device__ __forceinline__ void dense_split(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW, CN = 2 * NT * 4;
    extern __shared__ uint32_t sm[];
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, ldS = p.ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3, rg = blockIdx.x;
    uint32_t* tile = sm + warp * 1024;
    int* red = reinterpret_cast<int*>(sm + SW * 1024);
    const int segs = k / 128, P = (segs + PIECE - 1) / PIECE;
    float acc[CN];
#pragma unroll
    for (int i = 0; i < CN; i++) acc[i] = 0.0f;
    // the warp's next segment (the next of this piece, else its first of the next piece) is loaded before this one is decoded
    auto next_seg = [&](int g) { const int e = min((g / PIECE + 1) * PIECE, segs); return g + SW < e ? g + SW : (e + warp < segs ? e + warp : -1); };
    uint32_t wn[NW];
    if (warp < segs) {
        const uint32_t* src = W + ((size_t)(rg * segs + warp) * NW) * 32 + lane;
#pragma unroll
        for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
    }
    for (int pc = 0; pc < P; pc++) {
        int c[2][NT][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) c[mt][nt][j] = 0;
        const int gend = min((pc + 1) * PIECE, segs);
        for (int g = pc * PIECE + warp; g < gend; g += SW) {
            uint32_t w[NW];
#pragma unroll
            for (int i = 0; i < NW; i++) w[i] = wn[i];
            const int g2 = next_seg(g);
            if (g2 >= 0) {
                const uint32_t* src = W + ((size_t)(rg * segs + g2) * NW) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
            }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 128; t += 4) tile[tile_at<NT>(lane, t / 4)] = Fmt<NB>::codes(w, t);
            __syncwarp();
            mma_segment<NT>(tile, p.xq, k, g, gq, tig, c);
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) red[(warp * CN + (mt * NT + nt) * 4 + j) * 32 + lane] = c[mt][nt][j];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int idx = (mt * NT + nt) * 4 + j, tok = nt * 8 + tig * 2 + (j & 1);
                        int S = 0;
                        for (int w2 = 0; w2 < SW; w2++) S += red[(w2 * CN + idx) * 32 + lane];
                        acc[idx] = fmaf((float)S, p.steps[pc * ldS + tok], acc[idx]);
                    }
        }
        __syncthreads();
    }
    if (warp == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int row = rg * 32 + mt * 16 + gq + (j >= 2 ? 8 : 0), tok = nt * 8 + tig * 2 + (j & 1);
                    if (tok < p.rows) put(out + (size_t)tok * n + row, acc[(mt * NT + nt) * 4 + j] * p.scale[row] * (1.0f / 32.0f));
                }
    }
}

// few weight rows (n < 16384), 17..64 rows: like dense_split, 8 warps share one 32-row group and split its segments, with
// up to 8 n8 tiles; the warps' exact int sums of a piece are joined with shared-memory integer atomics (order-independent)
template <int NB, int NT, typename O>
__device__ __forceinline__ void dense_split64(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW, CN = 2 * NT * 4;
    __shared__ uint32_t tiles[8][32 * 32];
    __shared__ int jsum[CN][32];
    __shared__ float facc[CN][32];  // warp 0's float sums (in shared memory to keep registers for the tiles)
    const uint32_t* __restrict__ W = p.w;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int n = p.n, k = p.k, ldS = p.ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3, rg = blockIdx.x;
    uint32_t* tile = tiles[warp];
    const int segs = k / 128, P = (segs + PIECE - 1) / PIECE;
    for (int i = threadIdx.x; i < CN * 32; i += 256) { (&jsum[0][0])[i] = 0; (&facc[0][0])[i] = 0.0f; }
    __syncthreads();
    auto next_seg = [&](int g) { const int e = min((g / PIECE + 1) * PIECE, segs); return g + 8 < e ? g + 8 : (e + warp < segs ? e + warp : -1); };
    uint32_t wn[NW];
    if (warp < segs) {
        const uint32_t* src = W + ((size_t)(rg * segs + warp) * NW) * 32 + lane;
#pragma unroll
        for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
    }
    for (int pc = 0; pc < P; pc++) {
        int c[2][NT][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) c[mt][nt][j] = 0;
        const int gend = min((pc + 1) * PIECE, segs);
        for (int g = pc * PIECE + warp; g < gend; g += 8) {
            uint32_t w[NW];
#pragma unroll
            for (int i = 0; i < NW; i++) w[i] = wn[i];
            const int g2 = next_seg(g);
            if (g2 >= 0) {
                const uint32_t* src = W + ((size_t)(rg * segs + g2) * NW) * 32 + lane;
#pragma unroll
                for (int i = 0; i < NW; i++) wn[i] = __ldcs(src + i * 32);
            }
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 128; t += 4) tile[tile_at<NT>(lane, t / 4)] = Fmt<NB>::codes(w, t);
            __syncwarp();
            mma_segment<NT>(tile, p.xq, k, g, gq, tig, c);
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) atomicAdd(&jsum[(mt * NT + nt) * 4 + j][lane], c[mt][nt][j]);
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int idx = (mt * NT + nt) * 4 + j, tok = nt * 8 + tig * 2 + (j & 1);
                        facc[idx][lane] = fmaf((float)jsum[idx][lane], p.steps[pc * ldS + tok], facc[idx][lane]);
                        jsum[idx][lane] = 0;
                    }
        }
        __syncthreads();
    }
    if (warp == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int row = rg * 32 + mt * 16 + gq + (j >= 2 ? 8 : 0), tok = nt * 8 + tig * 2 + (j & 1);
                    if (tok < p.rows) put(out + (size_t)tok * n + row, facc[(mt * NT + nt) * 4 + j][lane] * p.scale[row] * (1.0f / 32.0f));
                }
    }
}

// every code of a staged matrix (the checks): out [rows][segs * 128] int8; grid (segs, rows / 32), 32 threads
template <int NB>
__device__ __forceinline__ void codes_decode(const MuseDenseP& p) {
    constexpr int NW = Fmt<NB>::NW;
    const int segs = p.k / 128, g = blockIdx.x, r = blockIdx.y * 32 + threadIdx.x;
    uint32_t* out = static_cast<uint32_t*>(p.out);
    uint32_t w[NW];
#pragma unroll
    for (int i = 0; i < NW; i++) w[i] = p.w[(((size_t)(r / 32) * segs + g) * NW + i) * 32 + r % 32];
#pragma unroll
    for (int t = 0; t < 128; t += 4) out[(size_t)r * segs * 32 + g * 32 + t / 4] = Fmt<NB>::codes(w, t);
}
