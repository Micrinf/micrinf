// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Weight decoders of the Muse matrices: a segment of 128 weights is NW words; codes(w, t) gives the int8 codes of weights
// t .. t + 3 as one u32 (one per byte), ready for __dp4a / mma.s8. A weight's value in the rotated domain is
// code * scale[row] / 32. Ports of the Metal engine's trellis decoders (kernels/muse_trellis.metal) and of the v5 pack's
// reference decoders (tflib swar_decode).
//
// Format ids (NB): 9 / 11 BCQ *x1 (bw16_1_x1, r16_2_x1); 192 .. 640 the 3INST trellis of the base model (C5 codebook,
// NB = bits per segment); 1024 the 8-bit C8 trellis (the embedding, the shipped draft's convolution projections);
// 1100 + B fragment-major (FM) T4-L18 with B words per row and segment (fm.cuh); 7012 / 7016 FM N3F 3.0 / N3F2 4.0. The
// T4 / TF ids of the pack's own word order (1000 + B, 2012, 3016) are the FM ids' sources: the loader permutes them.
#pragma once

constexpr uint32_t ONES = 0x01010101u;
__device__ __forceinline__ uint32_t parity4(uint32_t x) { return ((x * ONES) >> 24) & 1u; }
__device__ __forceinline__ uint32_t hamming(uint32_t info, bool second) { return second ? info ^ (parity4(info) * ONES) : info; }

// ---- BCQ *x1 (the v5 pack's bw16_1_x1 and r16_2_x1 matrices, packed at load from their level indices)
enum : uint32_t { BCQ_R16 = 1, BCQ_BW16 = 2 };
template <int NW> struct Bcq;
template <> struct Bcq<9> { enum : uint32_t { CORE = BCQ_BW16, CW = 5, F = 1, K = 20, W0 = 35, W1 = 65, WF = 115 }; };   // bw16_1_x1
template <> struct Bcq<11> { enum : uint32_t { CORE = BCQ_R16, CW = 3, F = 2, K = 26, W0 = 24, W1 = 60, WF = 40 }; };   // r16_2_x1

template <uint32_t CORE>
__device__ __forceinline__ void bcq_core(const uint32_t* w, uint32_t b, bool second, uint32_t& c0, uint32_t& c1) {
    if constexpr (CORE == BCQ_R16) {
        const uint32_t k = b / 2, raw = w[k / 4] >> (2 * (k & 3));
        const uint32_t a = raw & ONES, low = (raw >> 1) & 0x00010101u;
        const uint32_t u = second ? low | (parity4(a ^ low) << 24) : a;
        const uint32_t v = (b & 1) ? hamming((w[2] >> k) & ONES, second) : 0;
        c0 = ((raw >> 25) & 1) * ONES;
        c1 = u ^ v;
    } else {
        const uint32_t k = b / 2, raw = w[k / 2] >> (4 * (k & 1));
        const uint32_t r0a = raw & ONES, r0b = (raw >> 1) & ONES, r1a = (raw >> 2) & ONES, r1b = (raw >> 3) & ONES;
        const uint32_t low = r1b & 0x00FFFFFFu, info = hamming((w[4] >> k) & ONES, second);
        if (b & 1) {
            c0 = info ^ ((r1b >> 24) * ONES);
            c1 = second ? low | (parity4(r0a ^ r0b ^ r1a ^ low) << 24) : r1a;
        } else {
            c0 = info;
            c1 = second ? r0b : r0a;
        }
    }
}
template <uint32_t F>
__device__ __forceinline__ uint32_t bcq_free(const uint32_t* f, uint32_t o) {
    if constexpr (F == 1) return (f[o / 8] >> (o & 7)) & ONES;
    return (f[o / 4] >> (2 * (o & 3))) & 0x03030303u;
}
template <int NW>
__device__ __forceinline__ uint32_t bcq_codes(const uint32_t* w, uint32_t t) {
    using B = Bcq<NW>;
    uint32_t c0, c1;
    bcq_core<B::CORE>(w, t / 8, (t & 4) != 0, c0, c1);
    const uint32_t f = bcq_free<B::F>(w + B::CW, t / 4);
    return (B::K * ONES + c0 * B::W0 + c1 * B::W1 + f * B::WF) ^ 0x80808080u;
}

// ---- 3INST trellis (codebook C5 for the layer matrices and the head; C8 for NB == 1024)
template <int BOOK>
__device__ __forceinline__ uint32_t mix(uint32_t s) {
    constexpr uint32_t MUL = BOOK == 0 ? 936265119u : 293839371u;
    constexpr uint32_t ADD = BOOK == 0 ? 888060807u : 3955853116u;
    constexpr uint32_t MASK = BOOK == 0 ? 0x8FFF9FFFu : 0x9FFF9FFFu;
    constexpr uint32_t XOR = BOOK == 0 ? 0x30E52248u : 0x2085234Eu;
    return ((s * MUL + ADD) & MASK) ^ XOR;
}
template <int NB>
__device__ __forceinline__ uint32_t tr_value(const uint32_t* w, uint32_t t) {
    constexpr uint32_t NW = NB / 32;
    const uint32_t p = (t + 1) * NB / 128 - NB / 128;
    const uint32_t wi = p >> 5, sh = p & 31;
    const uint32_t s = sh <= 16 ? w[wi] >> sh : (w[wi] >> sh) | (w[wi + 1 < NW ? wi + 1 : 0] << (32 - sh));
    return mix<NB == 1024 ? 1 : 0>(s & 0xFFFFu);
}
// two values at once in half2: fp16(lo + hi) * 32 + 1536 is whole, its low byte is the code
__device__ __forceinline__ uint32_t tr_pair(uint32_t va, uint32_t vb) {
    const uint32_t lo = __byte_perm(va, vb, 0x5410), hi = __byte_perm(va, vb, 0x7632);
    const __half2 s = __hadd2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&hi));
    const __half2 b = __hfma2(s, __half2half2(__float2half(32.0f)), __half2half2(__float2half(1536.0f)));
    return *reinterpret_cast<const uint32_t*>(&b);
}
template <int NB>
__device__ __forceinline__ uint32_t tr_codes(const uint32_t* w, uint32_t t) {
    const uint32_t a = tr_pair(tr_value<NB>(w, t), tr_value<NB>(w, t + 1));
    const uint32_t b = tr_pair(tr_value<NB>(w, t + 2), tr_value<NB>(w, t + 3));
    return __byte_perm(a, b, 0x6420);
}

// ---- the L18 trellis family of the v5 pack (T4-L18: VQ4 ih2r codebook; TF-L18 N3F 3.0 and TFG-L18 N3F2 4.0: n3 codebook
// plus refinement planes): state st = t / 4 of a segment hashes the 18-bit window of trellis position 4 st + 3 (cyclic
// in the NWT trellis words) to four bytes
constexpr uint32_t TM0 = 2654435761u, TM1 = 2246822519u, TA0 = 0x7F4A7C15u, TA1 = 0x165667B1u;
__device__ __forceinline__ uint32_t rotl16(uint32_t v) { return (v << 16) | (v >> 16); }
template <int NWT>
__device__ __forceinline__ uint32_t l18_window(const uint32_t* w, uint32_t st) {
    constexpr uint32_t NB = NWT * 32;
    const uint32_t t = 4 * st + 3, p = (t + 1) * NB / 128 - NB / 128, wi = p >> 5, sh = p & 31;
    const uint32_t s = sh == 0 ? w[wi] : (w[wi] >> sh) | (w[wi + 1 < NWT ? wi + 1 : 0] << (32 - sh));
    return s & ((1u << 18) - 1);
}
// the FM ids as traits: S the id of the pack's own order, KIND 0 T4 / 3 TF, NWT trellis words, NF plane words per 4 states
// (plane bits at bit DSH of each byte), BADD = 128 - bias (code = byte ^ 0x80)
__host__ __device__ constexpr int trf_staged(int nb) { return nb == 7012 ? 2012 : nb == 7016 ? 3016 : nb >= 1107 && nb <= 1111 ? nb - 100 : nb; }
template <int NB> struct TrF {
    static constexpr int S = trf_staged(NB);
    static constexpr bool FM = S != NB;
    static constexpr int KIND = S < 2000 ? 0 : 3;
    static constexpr int NWT = S < 2000 ? S % 100 : 8;
    static constexpr int NF = S < 2000 ? 0 : S == 2012 ? 1 : 2;
    static constexpr int NW = NWT + 4 * NF;
    static constexpr int DSH = S == 3016 ? 2 : 3;
    static constexpr uint32_t BADD = S == 3016 ? 100u : 102u;
};
// the codes of one state from its 18-bit window s and its plane bits pv (already at bit DSH of each byte)
template <int KIND, uint32_t BADD>
__device__ __forceinline__ uint32_t trf_state(uint32_t s, uint32_t pv) {
    if constexpr (KIND == 0) {
        const uint32_t h0 = s * TM0 + TA0, h1 = s * TM1 + TA1;
        return ((h0 & 0x7F7F7F7Fu) + (rotl16(h1) & 0x7F7F7F7Fu) + 0x01010101u) ^ 0x80808080u;
    } else {
        const uint32_t h0 = s * TM0 + TA0, h1 = rotl16(s * TM1 + TA1);
        const uint32_t x = (h0 & 0x0F0F0F0Fu) + ((h0 >> 4) & 0x0F0F0F0Fu) + (h1 & 0x0F0F0F0Fu);
        return (x + pv + BADD * 0x01010101u) ^ 0x80808080u;
    }
}
// plane bits of state j of a lane-aligned plane word pw (F1: bit 8 b + j; F2: bits 8 b + 2 (j & 3)), at bit DSH
template <int NF, int DSH>
__device__ __forceinline__ uint32_t trf_plane(uint32_t pw, uint32_t j) {
    if constexpr (NF == 0) return 0;
    else if constexpr (NF == 1) { const uint32_t sh = j & 7; return (sh <= DSH ? pw << (DSH - sh) : pw >> (sh - DSH)) & (0x01010101u << DSH); }
    else { const uint32_t at = 2 * (j & 3); return (at <= DSH ? pw << (DSH - at) : pw >> (at - DSH)) & (0x03030303u << DSH); }
}
// the pack's own order (word-major per row): the decode of a T4 / TF matrix before the FM permutation (the checks)
template <int S>
__device__ __forceinline__ uint32_t trf_codes(const uint32_t* w, uint32_t t) {
    constexpr int KIND = S < 2000 ? 0 : 3, NWT = S < 2000 ? S % 100 : 8, NF = S < 2000 ? 0 : S == 2012 ? 1 : 2;
    constexpr int DSH = S == 3016 ? 2 : 3;
    constexpr uint32_t BADD = S == 3016 ? 100u : 102u;
    const uint32_t st = t >> 2, s = l18_window<NWT>(w, st);
    uint32_t pv = 0;
    if constexpr (NF == 1) pv = trf_plane<1, DSH>(w[NWT + (st >> 3)], st);
    else if constexpr (NF == 2) pv = trf_plane<2, DSH>(w[NWT + (st >> 2)], st);
    return trf_state<KIND, BADD>(s, pv);
}

// codes4 and words per segment of a format (staged formats: the words of a segment are word-major [NW][32 rows])
template <int NB> struct Fmt {
    static constexpr bool FM = TrF<NB>::FM;
    static constexpr int NW = FM ? TrF<NB>::NW : NB < 32 ? NB : NB / 32;
    __device__ __forceinline__ static uint32_t codes(const uint32_t* w, uint32_t t) {
        if constexpr (FM) return 0;  // decoded by warps (fm.cuh fm_decode), never per row
        else if constexpr (NB < 32) return bcq_codes<NB>(w, t);
        else return tr_codes<NB>(w, t);
    }
};
