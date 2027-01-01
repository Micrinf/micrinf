// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Fragment-major (FM) T4-L18, N3F 3.0 and N3F2 4.0 matrices (ids 1100 + B, 7012, 7016): the pack's words of a matrix,
// permuted at load (crates/engine/cuda/src/muse/codes.rs fm_permute) so that the mma.m16n8k32 A fragments decode straight
// from a lane's own words. No re-encode, the same bytes, the same codes: the int sums of a piece are exact, so every row's
// result has the bits of the staged decode.
//
// Layout of one segment block (32 rows, 32 B words): lane L = 4 gq + tig owns B words: uint4 slabs (128 words each) for its
// words 0 .. 4 Q - 1 (Q = B / 4), then a uint2 slab (64 words) and / or a uint32 slab (32 words) for the rest. In T4 the run
// of states 8 tig .. 8 tig + 7 of a row starts at stream bit 8 B tig + C (C = B - B / 4) and its windows need E = 18 - B bits
// past its own 8 B. Lane bits [E rs, E rs + E) hold the first E bits of the run of row gq + 8 rs (the heads, 4 E bits), lane
// bits 4 E + rs (8 B - E) + [0, 8 B - E) the rest of that run (the bodies). The E bits past a run are the next lane's
// (tig + 1 mod 4) head: one or two shuffles per segment. The TF formats add NF uint4 plane slabs of 128 words after the
// trellis words: lane L holds plane word NWT + tig (F1) or NWT + 2 tig + h (F2, slab h) of rows gq + 8 rs (lane-aligned:
// no shuffles). DIR: the 18-bit windows straight from the pieces (head, body, next lane's head) instead of the assembled
// run words (the T4 policy).
#pragma once

template <int B> struct T4G {
    static constexpr int C = B - B / 4, E = 18 - B, NN = (7 * B + 18 + 31) / 32, NH = (4 * E + 31) / 32;
};
template <int NB> __host__ __device__ constexpr bool fm_format() { return TrF<NB>::FM; }
template <int NB> struct FmT { using F = TrF<NB>; static constexpr int B = F::NWT, NW = F::NW, NF = F::NF; };

template <int NWS, int S0, int N>   // N (1..32) bits of a register word array from bit S0, at bit 0 (higher bits: garbage)
__device__ __forceinline__ uint32_t fm_bits(const uint32_t (&a)[NWS]) {
    constexpr int wi = S0 >> 5, o = S0 & 31;
    if constexpr (o + N <= 32) return a[wi] >> o;
    else return __funnelshift_r(a[wi], a[wi + 1], o);
}
template <int N> __device__ __forceinline__ constexpr uint32_t fm_mask() { return N >= 32 ? 0xFFFFFFFFu : ((1u << N) - 1u); }

template <int NB>
__device__ __forceinline__ void fm_load(const uint32_t* __restrict__ Wseg, int lane, uint32_t (&lw)[FmT<NB>::NW]) {
    constexpr int B = FmT<NB>::B, Q = B / 4, R = B % 4;
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(Wseg + 128 * q) + lane);
        lw[4 * q] = v.x; lw[4 * q + 1] = v.y; lw[4 * q + 2] = v.z; lw[4 * q + 3] = v.w;
    }
    if constexpr (R & 2) { const uint2 v = __ldcs(reinterpret_cast<const uint2*>(Wseg + 128 * Q) + lane); lw[4 * Q] = v.x; lw[4 * Q + 1] = v.y; }
    if constexpr (R & 1) lw[4 * Q + (R & 2)] = __ldcs(Wseg + 128 * Q + 64 * (R >> 1) + lane);
#pragma unroll
    for (int h = 0; h < FmT<NB>::NF; h++) {
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(Wseg + 32 * B + 128 * h) + lane);
        lw[B + 4 * h] = v.x; lw[B + 4 * h + 1] = v.y; lw[B + 4 * h + 2] = v.z; lw[B + 4 * h + 3] = v.w;
    }
}
template <int NB>   // the lane's words from a staged copy of the block (shared memory)
__device__ __forceinline__ void fm_load_plain(const uint32_t* base, int lane, uint32_t (&lw)[FmT<NB>::NW]) {
    constexpr int B = FmT<NB>::B, Q = B / 4, R = B % 4;
#pragma unroll
    for (int q = 0; q < Q; q++) {
        const uint4 v = reinterpret_cast<const uint4*>(base + 128 * q)[lane];
        lw[4 * q] = v.x; lw[4 * q + 1] = v.y; lw[4 * q + 2] = v.z; lw[4 * q + 3] = v.w;
    }
    if constexpr (R & 2) { const uint2 v = reinterpret_cast<const uint2*>(base + 128 * Q)[lane]; lw[4 * Q] = v.x; lw[4 * Q + 1] = v.y; }
    if constexpr (R & 1) lw[4 * Q + (R & 2)] = base[128 * Q + 64 * (R >> 1) + lane];
#pragma unroll
    for (int h = 0; h < FmT<NB>::NF; h++) {
        const uint4 v = reinterpret_cast<const uint4*>(base + 32 * B + 128 * h)[lane];
        lw[B + 4 * h] = v.x; lw[B + 4 * h + 1] = v.y; lw[B + 4 * h + 2] = v.z; lw[B + 4 * h + 3] = v.w;
    }
}
template <int B, int RS, int W, int NWS>   // word W of row RS's run stream (bits 32 W .. 32 W + 31)
__device__ __forceinline__ uint32_t fm_word(const uint32_t (&lw)[NWS], const uint32_t (&hn)[2]) {
    constexpr int E = 18 - B, lo = 32 * W, hi = 32 * W + 32;
    uint32_t v = 0;
    {   constexpr int a = lo, b = hi < E ? hi : E;   // own head
        if constexpr (a < b) { uint32_t x = fm_bits<NWS, E * RS + a, b - a>(lw); if constexpr (b < hi) x &= fm_mask<b - a>(); v |= x << (a - lo); } }
    {   constexpr int a = lo > E ? lo : E, b = hi < 8 * B ? hi : 8 * B;   // own body
        if constexpr (a < b) { uint32_t x = fm_bits<NWS, 4 * E + RS * (8 * B - E) + a - E, b - a>(lw); if constexpr (b < hi) x &= fm_mask<b - a>(); v |= x << (a - lo); } }
    {   constexpr int a = lo > 8 * B ? lo : 8 * B, b = hi < 8 * B + E ? hi : 8 * B + E;   // the next lane's head
        if constexpr (a < b) { uint32_t x = fm_bits<2, E * RS + a - 8 * B, b - a>(hn); if constexpr (b < hi) x &= fm_mask<b - a>(); v |= x << (a - lo); } }
    return v;
}
template <int B, int RS, int J, int NWS>
__device__ __forceinline__ uint32_t fm_win(const uint32_t (&lw)[NWS], const uint32_t (&hn)[2]) {
    constexpr int E = 18 - B, BODY = 8 * B - E, o = B * J, e = o + 18;
    uint32_t v = 0;
    if constexpr (o < E) {   // own head
        constexpr int len = (e < E ? e : E) - o;
        uint32_t x = fm_bits<NWS, E * RS + o, len>(lw);
        if constexpr (o + len < e) x &= fm_mask<len>();
        v |= x;
    }
    constexpr int b0 = o > E ? o : E, b1 = e < 8 * B ? e : 8 * B;
    if constexpr (b0 < b1) {   // own body
        uint32_t x = fm_bits<NWS, 4 * E + RS * BODY + b0 - E, b1 - b0>(lw);
        if constexpr (b1 < e) x &= fm_mask<b1 - b0>();
        v |= x << (b0 - o);
    }
    constexpr int n0 = o > 8 * B ? o : 8 * B;
    if constexpr (n0 < e) v |= fm_bits<2, E * RS + n0 - 8 * B, e - n0>(hn) << (n0 - o);   // the next lane's head
    return v & ((1u << 18) - 1);
}
template <int NB, int RS, int J>
__device__ __forceinline__ uint32_t fm_state_direct(const uint32_t (&lw)[FmT<NB>::NW], const uint32_t (&hn)[2]) {
    using F = TrF<NB>;
    constexpr int B = FmT<NB>::B;
    const uint32_t st = fm_win<B, RS, J, FmT<NB>::NW>(lw, hn);
    uint32_t pv = 0;
    if constexpr (F::NF == 1) pv = trf_plane<1, F::DSH>(lw[B + RS], J);
    else if constexpr (F::NF == 2) pv = trf_plane<2, F::DSH>(lw[B + 4 * (J >> 2) + RS], J);
    return trf_state<F::KIND, F::BADD>(st, pv);
}
template <int NB, int RS, bool DIR = false>   // the 8 code words (states 8 tig + j) of row gq + 8 RS, as the staged decode gives them
__device__ __forceinline__ void fm_row(const uint32_t (&lw)[FmT<NB>::NW], const uint32_t (&hn)[2], uint32_t (&a)[8]) {
    using F = TrF<NB>;
    if constexpr (DIR) {
        a[0] = fm_state_direct<NB, RS, 0>(lw, hn); a[1] = fm_state_direct<NB, RS, 1>(lw, hn);
        a[2] = fm_state_direct<NB, RS, 2>(lw, hn); a[3] = fm_state_direct<NB, RS, 3>(lw, hn);
        a[4] = fm_state_direct<NB, RS, 4>(lw, hn); a[5] = fm_state_direct<NB, RS, 5>(lw, hn);
        a[6] = fm_state_direct<NB, RS, 6>(lw, hn); a[7] = fm_state_direct<NB, RS, 7>(lw, hn);
        return;
    }
    constexpr int B = FmT<NB>::B, NWS = FmT<NB>::NW, NN = T4G<B>::NN;
    static_assert(NN <= 4, "fm: a run stream of at most 4 words");
    uint32_t nn[NN];
    nn[0] = fm_word<B, RS, 0, NWS>(lw, hn);
    if constexpr (NN > 1) nn[1] = fm_word<B, RS, 1, NWS>(lw, hn);
    if constexpr (NN > 2) nn[2] = fm_word<B, RS, 2, NWS>(lw, hn);
    if constexpr (NN > 3) nn[3] = fm_word<B, RS, 3, NWS>(lw, hn);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int off = B * j, k0 = off >> 5, sh = off & 31;
        const uint32_t st = (sh + 18 <= 32 ? nn[k0] >> sh : __funnelshift_r(nn[k0], nn[k0 + 1], sh)) & ((1u << 18) - 1);
        uint32_t pv = 0;
        if constexpr (F::NF == 1) pv = trf_plane<1, F::DSH>(lw[B + RS], j);
        else if constexpr (F::NF == 2) pv = trf_plane<2, F::DSH>(lw[B + 4 * (j >> 2) + RS], j);
        a[j] = trf_state<F::KIND, F::BADD>(st, pv);
    }
}
template <int B, int NWS> __device__ __forceinline__ void fm_heads(const uint32_t (&lw)[NWS], int lane, uint32_t (&hn)[2]) {
    const int src = (lane & ~3) | ((lane + 1) & 3);
    hn[0] = __shfl_sync(0xFFFFFFFFu, lw[0], src);
    hn[1] = T4G<B>::NH > 1 ? __shfl_sync(0xFFFFFFFFu, lw[1], src) : 0u;
}
template <int NB, bool DIR = false>   // lane (gq, tig): a8[rs][j] = code word of state 8 tig + j of row gq + 8 rs
__device__ __forceinline__ void fm_decode(const uint32_t (&lw)[FmT<NB>::NW], int lane, uint32_t (&a8)[4][8]) {
    uint32_t hn[2];
    fm_heads<FmT<NB>::B>(lw, lane, hn);
    fm_row<NB, 0, DIR>(lw, hn, a8[0]); fm_row<NB, 1, DIR>(lw, hn, a8[1]); fm_row<NB, 2, DIR>(lw, hn, a8[2]); fm_row<NB, 3, DIR>(lw, hn, a8[3]);
}
// the words that row set Q's decode reads (the tile kernels' row-set loads): words 0 .. NH - 1 (all heads, also the
// next lane's through the shuffles), the words of row Q's body, and plane word Q of each slab
template <int NB, int Q> __host__ __device__ constexpr bool fm_need_word(int i) {
    constexpr int B = FmT<NB>::B, E = 18 - B, BODY = 8 * B - E;
    if (i >= B) return ((i - B) & 3) == Q;
    if (i < T4G<B>::NH) return true;
    return 32 * i < 4 * E + (Q + 1) * BODY && 32 * i + 32 > 4 * E + Q * BODY;
}
// the lane's words that row set Q needs (the others 0): whole vector slabs where any word is needed, plane words one by one
template <int NB, int Q, bool GLOBAL>
__device__ __forceinline__ void fm_load_sel(const uint32_t* __restrict__ base, int lane, uint32_t (&lw)[FmT<NB>::NW]) {
    constexpr int B = FmT<NB>::B, Q4 = B / 4, R = B % 4;
#pragma unroll
    for (int i = 0; i < FmT<NB>::NW; i++) lw[i] = 0u;
#pragma unroll
    for (int q = 0; q < Q4; q++)
        if (fm_need_word<NB, Q>(4 * q) || fm_need_word<NB, Q>(4 * q + 1) || fm_need_word<NB, Q>(4 * q + 2) || fm_need_word<NB, Q>(4 * q + 3)) {
            const uint4* p = reinterpret_cast<const uint4*>(base + 128 * q) + lane;
            const uint4 v = GLOBAL ? __ldcs(p) : *p;
            lw[4 * q] = v.x; lw[4 * q + 1] = v.y; lw[4 * q + 2] = v.z; lw[4 * q + 3] = v.w;
        }
    if constexpr (R & 2) {
        if (fm_need_word<NB, Q>(4 * Q4) || fm_need_word<NB, Q>(4 * Q4 + 1)) {
            const uint2* p = reinterpret_cast<const uint2*>(base + 128 * Q4) + lane;
            const uint2 v = GLOBAL ? __ldcs(p) : *p;
            lw[4 * Q4] = v.x; lw[4 * Q4 + 1] = v.y;
        }
    }
    if constexpr (R & 1) {
        if (fm_need_word<NB, Q>(4 * Q4 + (R & 2))) { const uint32_t* p = base + 128 * Q4 + 64 * (R >> 1) + lane; lw[4 * Q4 + (R & 2)] = GLOBAL ? __ldcs(p) : *p; }
    }
#pragma unroll
    for (int h = 0; h < FmT<NB>::NF; h++) { const uint32_t* p = base + 32 * B + 128 * h + 4 * lane + Q; lw[B + 4 * h + Q] = GLOBAL ? __ldcs(p) : *p; }
}
template <int NB, bool GLOBAL>   // fm_load_sel of the row set given at run time
__device__ __forceinline__ void fm_load_set(const uint32_t* __restrict__ base, int lane, int set, uint32_t (&lw)[FmT<NB>::NW]) {
    switch (set) {
        case 0: fm_load_sel<NB, 0, GLOBAL>(base, lane, lw); break;
        case 1: fm_load_sel<NB, 1, GLOBAL>(base, lane, lw); break;
        case 2: fm_load_sel<NB, 2, GLOBAL>(base, lane, lw); break;
        default: fm_load_sel<NB, 3, GLOBAL>(base, lane, lw); break;
    }
}
// the tile kernels' quarter Q: warp Q decodes row set Q (rows gq + 8 Q), each lane 8 states, into tile[row * 32 + (word ^ row)]
// (decode_quarter's tile and swizzle; conflict-free stores)
template <int NB, int Q, bool DIR = false>
__device__ __forceinline__ void fm_quarter(const uint32_t (&lw)[FmT<NB>::NW], uint32_t* tile, int lane) {
    uint32_t hn[2], a[8];
    fm_heads<FmT<NB>::B>(lw, lane, hn);
    fm_row<NB, Q, DIR>(lw, hn, a);
    const int row = (lane >> 2) + 8 * Q, tig = lane & 3;
#pragma unroll
    for (int j = 0; j < 8; j++) tile[row * 32 + ((8 * tig + j) ^ row)] = a[j];
}
// the products of one segment from the decoded fragments: the 16-byte B fragment order (a lane's token row, 32 consecutive
// bytes at tig * 32; A word 8 tig + j), the same column permutation on both sides as mma_segment's, any NT
template <int NT>
__device__ __forceinline__ void fm_mma(const uint32_t (&a8)[4][8], const int8_t* __restrict__ xq, int k, int g, int gq, int tig, int (&c)[2][NT][4]) {
#pragma unroll
    for (int half = 0; half < 2; half++) {
        uint4 xv[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
            xv[nt] = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)(nt * 8 + gq) * k + g * 128 + tig * 32) + half);
#pragma unroll
        for (int kh = 0; kh < 2; kh++) {
            const int j = half * 4 + kh * 2;
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const uint32_t a[4] = {a8[2 * mt][j], a8[2 * mt + 1][j], a8[2 * mt][j + 1], a8[2 * mt + 1][j + 1]};
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma_s8(c[mt][nt], a, kh ? xv[nt].z : xv[nt].x, kh ? xv[nt].w : xv[nt].y);
            }
        }
    }
}

// 1..4 rows, dp4a: a block per 32-row group, WARPS warps split its segments (WARPS = 1: shuffles only). Lane (gq, tig)
// sums its 32 columns of rows gq + 8 rs; the 4 lanes of a row join by shuffles, the warps in shared memory. PF loads the
// next segment's words before this one is decoded. The float join is dense_rows'.
template <int NB, int M, int WARPS, bool PF, typename O, bool DIR = false>
__device__ __forceinline__ void fm_rows(const MuseDenseP& p) {
    const uint32_t* __restrict__ W = p.w;
    const float* __restrict__ scale = p.scale;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int8_t* __restrict__ xq = p.xq;
    const float* __restrict__ steps = p.steps;
    const int n = p.n, k = p.k, ldS = p.ld;
    constexpr int B = FmT<NB>::NW;   // (words per row and segment)
    __shared__ int red[WARPS > 1 ? 5 * WARPS * M * 32 : 1];  // up to 5 pieces
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, rg = blockIdx.x, gq = lane >> 2, tig = lane & 3;
    const int segs = k / 128, P = (segs + PIECE - 1) / PIECE;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.0f;
    uint32_t wn[B];
    if (PF && wp < segs) fm_load<NB>(W + ((size_t)(rg * segs + wp) * B) * 32, lane, wn);
    for (int p = 0; p < P; p++) {
        int s[M][4];
#pragma unroll
        for (int m = 0; m < M; m++)
#pragma unroll
            for (int rs = 0; rs < 4; rs++) s[m][rs] = 0;
        const int gend = min((p + 1) * PIECE, segs);
        for (int g = p * PIECE + wp; g < gend; g += WARPS) {
            uint32_t lw[B];
            if constexpr (PF) {
#pragma unroll
                for (int i = 0; i < B; i++) lw[i] = wn[i];
                const int e = min((g / PIECE + 1) * PIECE, segs);
                const int g2 = g + WARPS < e ? g + WARPS : (e + wp < segs ? e + wp : -1);
                if (g2 >= 0) fm_load<NB>(W + ((size_t)(rg * segs + g2) * B) * 32, lane, wn);
            } else {
                fm_load<NB>(W + ((size_t)(rg * segs + g) * B) * 32, lane, lw);
            }
            uint32_t a8[4][8];
            fm_decode<NB, DIR>(lw, lane, a8);
#pragma unroll
            for (int m = 0; m < M; m++) {
                const int4* xp = reinterpret_cast<const int4*>(xq + (size_t)m * k + g * 128 + tig * 32);
                const int4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int rs = 0; rs < 4; rs++)
#pragma unroll
                    for (int j = 0; j < 8; j++) s[m][rs] = __dp4a((int)a8[rs][j], xw[j], s[m][rs]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; m++)
#pragma unroll
            for (int rs = 0; rs < 4; rs++) {
                s[m][rs] += __shfl_xor_sync(0xFFFFFFFFu, s[m][rs], 1);
                s[m][rs] += __shfl_xor_sync(0xFFFFFFFFu, s[m][rs], 2);
            }
        if constexpr (WARPS == 1) {   // lane (gq, tig) keeps row gq + 8 tig
#pragma unroll
            for (int m = 0; m < M; m++) {
                const int S = tig == 0 ? s[m][0] : tig == 1 ? s[m][1] : tig == 2 ? s[m][2] : s[m][3];
                acc[m] = fmaf((float)S, steps[p * ldS + m], acc[m]);
            }
        } else if (tig == 0) {
#pragma unroll
            for (int m = 0; m < M; m++)
#pragma unroll
                for (int rs = 0; rs < 4; rs++) red[((p * WARPS + wp) * M + m) * 32 + gq + 8 * rs] = s[m][rs];
        }
    }
    if constexpr (WARPS == 1) {
        const int row = rg * 32 + gq + 8 * tig;
#pragma unroll
        for (int m = 0; m < M; m++) put(out + (size_t)m * n + row, acc[m] * scale[row] * (1.0f / 32.0f));
    } else {
        __syncthreads();
        if (wp == 0) {
            const int row = rg * 32 + lane;
#pragma unroll
            for (int m = 0; m < M; m++) {
                float a = 0.0f;
                for (int p = 0; p < P; p++) {
                    int S = 0;
                    for (int w = 0; w < WARPS; w++) S += red[((p * WARPS + w) * M + m) * 32 + lane];
                    a = fmaf((float)S, steps[p * ldS + m], a);
                }
                put(out + (size_t)m * n + row, a * scale[row] * (1.0f / 32.0f));
            }
        }
    }
}

// 5..64 rows, a warp per 32-row group (4 per block): decode to registers, NT n8 tiles; PF: next segment prefetched
template <int NB, int NT, bool PF, typename O, bool DIR = false>
__device__ __forceinline__ void fm_mma_rows(const MuseDenseP& p) {
    const uint32_t* __restrict__ W = p.w;
    const float* __restrict__ scale = p.scale;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int8_t* __restrict__ xq = p.xq;
    const float* __restrict__ steps = p.steps;
    const int n = p.n, k = p.k, ldS = p.ld, mvalid = p.rows;
    constexpr int B = FmT<NB>::NW;   // (words per row and segment)
    const int rg = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (rg * 32 >= n) return;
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
    uint32_t wn[B];
    if constexpr (PF) fm_load<NB>(W + ((size_t)rg * segs * B) * 32, lane, wn);
    for (int g = 0; g < segs; g++) {
        uint32_t lw[B];
        if constexpr (PF) {
#pragma unroll
            for (int i = 0; i < B; i++) lw[i] = wn[i];
            if (g + 1 < segs) fm_load<NB>(W + ((size_t)(rg * segs + g + 1) * B) * 32, lane, wn);
        } else {
            fm_load<NB>(W + ((size_t)(rg * segs + g) * B) * 32, lane, lw);
        }
        uint32_t a8[4][8];
        fm_decode<NB, DIR>(lw, lane, a8);
        fm_mma<NT>(a8, xq, k, g, gq, tig, c);
        if ((g + 1) % PIECE == 0 || g + 1 == segs) {
            const int p = g / PIECE;
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int tok = nt * 8 + tig * 2 + (j & 1);
                        acc[mt][nt][j] = fmaf((float)c[mt][nt][j], steps[p * ldS + tok], acc[mt][nt][j]);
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
                if (tok < mvalid) put(out + (size_t)tok * n + row, acc[mt][nt][j] * scale[row] * (1.0f / 32.0f));
            }
}

// 5..64 rows, SW warps share one 32-row group and split its segments (n < 16384, or the draft's big matrices and the measured gate / up cases at 5..16 rows); the warps' exact
// int sums of a piece join with shared-memory integer atomics (order-independent), then warp 0 applies the step
template <int NB, int NT, int SW, bool PF, typename O, bool DIR = false>
__device__ __forceinline__ void fm_split(const MuseDenseP& p) {
    const uint32_t* __restrict__ W = p.w;
    const float* __restrict__ scale = p.scale;
    O* __restrict__ out = static_cast<O*>(p.out);
    const int8_t* __restrict__ xq = p.xq;
    const float* __restrict__ steps = p.steps;
    const int n = p.n, k = p.k, ldS = p.ld, mvalid = p.rows;
    constexpr int B = FmT<NB>::NW, CN = 2 * NT * 4;   // (B: words per row and segment)
    __shared__ int jsum[CN][32];
    __shared__ float facc[CN][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3, rg = blockIdx.x;
    const int segs = k / 128, P = (segs + PIECE - 1) / PIECE;
    for (int i = threadIdx.x; i < CN * 32; i += SW * 32) { (&jsum[0][0])[i] = 0; (&facc[0][0])[i] = 0.0f; }
    __syncthreads();
    auto next_seg = [&](int g) { const int e = min((g / PIECE + 1) * PIECE, segs); return g + SW < e ? g + SW : (e + warp < segs ? e + warp : -1); };
    uint32_t wn[B];
    if (PF && warp < segs) fm_load<NB>(W + ((size_t)(rg * segs + warp) * B) * 32, lane, wn);
    for (int p = 0; p < P; p++) {
        int c[2][NT][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int j = 0; j < 4; j++) c[mt][nt][j] = 0;
        const int gend = min((p + 1) * PIECE, segs);
        for (int g = p * PIECE + warp; g < gend; g += SW) {
            uint32_t lw[B];
            if constexpr (PF) {
#pragma unroll
                for (int i = 0; i < B; i++) lw[i] = wn[i];
                const int g2 = next_seg(g);
                if (g2 >= 0) fm_load<NB>(W + ((size_t)(rg * segs + g2) * B) * 32, lane, wn);
            } else {
                fm_load<NB>(W + ((size_t)(rg * segs + g) * B) * 32, lane, lw);
            }
            uint32_t a8[4][8];
            fm_decode<NB, DIR>(lw, lane, a8);
            fm_mma<NT>(a8, xq, k, g, gq, tig, c);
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
                        facc[idx][lane] = fmaf((float)jsum[idx][lane], steps[p * ldS + tok], facc[idx][lane]);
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
                    if (tok < mvalid) put(out + (size_t)tok * n + row, facc[(mt * NT + nt) * 4 + j][lane] * scale[row] * (1.0f / 32.0f));
                }
    }
}

// every code of an FM matrix (verification): a warp per segment and row group, out [rows][segs * 128] int8
template <int NB>
__device__ __forceinline__ void fm_codes_decode(const MuseDenseP& p) {
    const uint32_t* __restrict__ W = p.w;
    uint32_t* __restrict__ out = static_cast<uint32_t*>(p.out);
    const int segs = p.k / 128;
    constexpr int B = FmT<NB>::NW;   // (words per row and segment)
    const int g = blockIdx.x, lane = threadIdx.x, gq = lane >> 2, tig = lane & 3;
    uint32_t lw[B], a8[4][8];
    fm_load<NB>(W + ((size_t)blockIdx.y * segs + g) * B * 32, lane, lw);
    fm_decode<NB>(lw, lane, a8);
#pragma unroll
    for (int rs = 0; rs < 4; rs++)
#pragma unroll
        for (int j = 0; j < 8; j++) out[(size_t)(blockIdx.y * 32 + gq + 8 * rs) * segs * 32 + g * 32 + 8 * tig + j] = a8[rs][j];
}

