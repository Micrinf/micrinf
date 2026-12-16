// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// The mul1 byte-sum formulation and the vpmaddubsw / vpmaddwd accumulate follow ExLlamaV3's CPU MoE kernel
// (exllamav3_ext/cpu/moe_mul1.cpp, MIT License, Copyright (c) 2025 Turboderp); see trellis_cpu.h.

#include "trellis_cpu.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(__x86_64__)
#include <immintrin.h>
#define TRELLIS_CPU_TARGET __attribute__((target("avx2,fma,f16c")))
#endif

namespace micrinf
{
namespace trellis_cpu
{
//! The store's 3INST constants per rate code (MULT, ADD, MASK, XOR; store.json inst3, set by the engine); QTIP's
//! by default.
uint32_t gInst3[8][4] = {{89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u}, {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u},
    {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u}, {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u},
    {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u}, {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u},
    {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u}, {89226354u, 64248484u, 0x8FFF8FFFu, 0x3B603B60u}};
#if defined(__x86_64__)
namespace
{
constexpr uint32_t kMULT = 0x83DCD12Du;
//! A row goes wide (two int8 rows) when more than 1 / kWIDE_ZERO_DIV of its activations would round to zero.
constexpr int32_t kWIDE_ZERO_DIV = 16;
constexpr int32_t kWIDE_LEVELS = 127 * 128;

//! mul1 value of a state with byte sum b exactly as the GPU computes it, fp16(1024 + b) * kInv + kBias, written as
//! kInv * b + c0 (one FP16 rounding apart from ExLlamaV3's (b - 510) * kInv).
struct Codebook
{
    float kInv;
    float c0;
};

TRELLIS_CPU_TARGET Codebook codebook()
{
    float const kInv = _cvtsh_ss(0x1EEE);
    return {kInv, 1024.0F * kInv + _cvtsh_ss(0xC931)};
}

TRELLIS_CPU_TARGET inline int32_t hsum(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

TRELLIS_CPU_TARGET inline int32_t hsum4(__m128i s)
{
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

//! Integer dot products of one unit over its 128 states: one row of a 2048-wide projection (lanes = 16 segments) or
//! one group of four rows of a 512-wide one (lanes = 4 rows x 4 segments). The 16 words of word index w of the unit
//! are contiguous at base + w * wordStride. acc[s][h] receives sum bytesum * x8 per lane for activation slot s.
//! Words per segment: K-bit records (N = 0) carry a 16-bit first state and 127 K-bit steps, u32-padded; fmt2
//! tail-biting segments (N > 0) are exactly N bits.
template <int32_t K, int32_t N>
constexpr int32_t segWords()
{
    return N > 0 ? N / 32 : (127 * K + 16 + 31) / 32;
}

//! Bit offset of state t: K t, or fmt2's floor((t + 1) N / 128) - floor(N / 128) (windows wrap modulo N).
template <int32_t K, int32_t N>
constexpr int32_t statePos(int32_t t)
{
    return N > 0 ? ((t + 1) * N) / 128 - N / 128 : K * t;
}

template <int32_t K, int32_t N, bool kNarrow, int32_t kSlots>
TRELLIS_CPU_TARGET inline void unitDot(
    uint32_t const* base, int32_t wordStride, int32_t const* const (&xd)[kSlots], __m256i (&acc)[kSlots][2])
{
    constexpr int32_t kW = segWords<K, N>();
    __m256i const mult = _mm256_set1_epi32(static_cast<int32_t>(kMULT));
    __m256i const ones = _mm256_set1_epi32(0x01010101);
    __m256i const mask = _mm256_set1_epi32(0xffff);
#pragma GCC unroll 8
    for (int32_t s = 0; s < kSlots; ++s)
    {
        acc[s][0] = _mm256_setzero_si256();
        acc[s][1] = _mm256_setzero_si256();
    }
#pragma GCC unroll 128
    for (int32_t t = 0; t < kSEGMENT; ++t)
    {
        int32_t const bit = statePos<K, N>(t);
        int32_t const w = N > 0 ? (bit >> 5) % kW : bit >> 5;
        int32_t const w1 = N > 0 ? ((bit >> 5) + 1) % kW : (bit >> 5) + 1;
        int32_t const sh = bit & 31;
        auto const* cw = reinterpret_cast<__m256i const*>(base + w * wordStride);
        __m256i lo;
        __m256i hi;
        if (sh <= 16)
        {
            lo = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw), sh), mask);
            hi = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw + 1), sh), mask);
        }
        else
        {
            auto const* nw = reinterpret_cast<__m256i const*>(base + w1 * wordStride);
            lo = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw), sh),
                                      _mm256_slli_epi32(_mm256_loadu_si256(nw), 32 - sh)),
                mask);
            hi = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw + 1), sh),
                                      _mm256_slli_epi32(_mm256_loadu_si256(nw + 1), 32 - sh)),
                mask);
        }
        // Byte pair sums (<= 510) of the product, kept apart from the activation so vpmaddubsw cannot saturate.
        __m256i const p0 = _mm256_maddubs_epi16(_mm256_mullo_epi32(lo, mult), ones);
        __m256i const p1 = _mm256_maddubs_epi16(_mm256_mullo_epi32(hi, mult), ones);
#pragma GCC unroll 8
        for (int32_t s = 0; s < kSlots; ++s)
        {
            __m256i x0;
            __m256i x1;
            if (kNarrow)
            {
                x0 = _mm256_load_si256(reinterpret_cast<__m256i const*>(xd[s] + t * 8));
                x1 = x0;
            }
            else
            {
                // 16 int16 activations stored so that unpacking with themselves gives (x, x) pairs for segments 0-7
                // (low) and 8-15 (high).
                __m256i const v = _mm256_load_si256(reinterpret_cast<__m256i const*>(xd[s] + t * 8));
                x0 = _mm256_unpacklo_epi16(v, v);
                x1 = _mm256_unpackhi_epi16(v, v);
            }
            acc[s][0] = _mm256_add_epi32(acc[s][0], _mm256_madd_epi16(p0, x0));
            acc[s][1] = _mm256_add_epi32(acc[s][1], _mm256_madd_epi16(p1, x1));
        }
    }
}

template <int32_t K, int32_t N, bool kNarrow, int32_t kSlots>
TRELLIS_CPU_TARGET void gemvSlots(uint32_t const* values, float const* scales, int32_t cols, Slot const* slots,
    int32_t rowBegin, int32_t rowEnd, float* out, int32_t outStride)
{
    constexpr int32_t kWords = segWords<K, N>();
    int32_t const segments = cols / kSEGMENT;
    Codebook const cb = codebook();
    float const norm = std::sqrt(static_cast<float>(cols));
    int32_t const* xd[kSlots];
    float mulQ[kSlots];
    float addQ[kSlots];
    float* outOf[kSlots];
    for (int32_t s = 0; s < kSlots; ++s)
    {
        xd[s] = slots[s].xd;
        mulQ[s] = slots[s].q * cb.kInv * norm;
        addQ[s] = slots[s].q * cb.c0 * static_cast<float>(slots[s].sum) * norm;
        outOf[s] = out + static_cast<int64_t>(slots[s].row) * outStride;
    }
    __m256i acc[kSlots][2];
    if (!kNarrow)
    {
        // One row per unit: row r of group g has its word w at ((g * kWords + w) * 4 + r) * segments.
        for (int32_t row = rowBegin; row < rowEnd; ++row)
        {
            uint32_t const* base = values + (static_cast<int64_t>(row >> 2) * kWords * 4 + (row & 3)) * segments;
            unitDot<K, N, kNarrow, kSlots>(base, 4 * segments, xd, acc);
            for (int32_t s = 0; s < kSlots; ++s)
            {
                float const total = static_cast<float>(hsum(_mm256_add_epi32(acc[s][0], acc[s][1])));
                outOf[s][row] += (total * mulQ[s] + addQ[s]) * scales[row];
            }
        }
        return;
    }
    // One group of four rows per unit; lanes are (row 0, segs 0-3), (row 1, ...) | (row 2, ...), (row 3, ...).
    for (int32_t group = rowBegin >> 2; group < (rowEnd >> 2); ++group)
    {
        uint32_t const* base = values + static_cast<int64_t>(group) * kWords * 4 * segments;
        unitDot<K, N, kNarrow, kSlots>(base, 4 * segments, xd, acc);
        int32_t const row = group * 4;
        for (int32_t s = 0; s < kSlots; ++s)
        {
            int32_t const parts[4] = {hsum4(_mm256_castsi256_si128(acc[s][0])),
                hsum4(_mm256_extracti128_si256(acc[s][0], 1)), hsum4(_mm256_castsi256_si128(acc[s][1])),
                hsum4(_mm256_extracti128_si256(acc[s][1], 1))};
            for (int32_t i = 0; i < 4; ++i)
            {
                outOf[s][row + i] += (static_cast<float>(parts[i]) * mulQ[s] + addQ[s]) * scales[row + i];
            }
        }
    }
}

TRELLIS_CPU_TARGET inline float hsumPs(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

constexpr int32_t codeOf(int32_t n)
{
    return n == 192 ? 0 : n == 256 ? 1 : n == 320 ? 2 : n == 384 ? 3 : n == 448 ? 4 : n == 512 ? 5 : n == 640 ? 6 : 7;
}

//! 3INST values of eight states (int32 lanes) with rate code C's constants, exactly as the kernels: m = ((s * MULT +
//! ADD) & MASK) ^ XOR, the two FP16 halves converted and added in f32 (exact for two FP16 values within 2^13 of each
//! other, as every table's halves are), one rounding to FP16 (nearest even), back to f32.
template <int32_t C>
TRELLIS_CPU_TARGET inline __m256 instValues(__m256i st)
{
    uint32_t const* k = gInst3[C];
    __m256i const m = _mm256_xor_si256(
        _mm256_and_si256(
            _mm256_add_epi32(_mm256_mullo_epi32(st, _mm256_set1_epi32(static_cast<int32_t>(k[0]))),
                _mm256_set1_epi32(static_cast<int32_t>(k[1]))),
            _mm256_set1_epi32(static_cast<int32_t>(k[2]))),
        _mm256_set1_epi32(static_cast<int32_t>(k[3])));
    // halves of states 0..3 and 4..7: (lo, hi) pairs; hadd gives the states in order 0 1 4 5 | 2 3 6 7
    __m256 const a = _mm256_cvtph_ps(_mm256_castsi256_si128(m));
    __m256 const b = _mm256_cvtph_ps(_mm256_extracti128_si256(m, 1));
    __m256 const v = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_hadd_ps(a, b), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xD8));
}

//! The int16 activation of each (x, x) pair lane as f32.
TRELLIS_CPU_TARGET inline __m256 pairX(__m256i x)
{
    return _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x, 16), 16));
}

//! unitDot for fmt2 tail-biting parts with the 3INST codebook: per state its exact value (instValues) times the
//! int8 activation, f32 accumulation (the 3INST value is not affine in a byte sum).
template <int32_t N, bool kNarrow, int32_t kSlots>
TRELLIS_CPU_TARGET inline void unitDotInst(
    uint32_t const* base, int32_t wordStride, int32_t const* const (&xd)[kSlots], __m256 (&acc)[kSlots][2])
{
    constexpr int32_t kW = N / 32;
    __m256i const mask = _mm256_set1_epi32(0xffff);
#pragma GCC unroll 8
    for (int32_t s = 0; s < kSlots; ++s)
    {
        acc[s][0] = _mm256_setzero_ps();
        acc[s][1] = _mm256_setzero_ps();
    }
#pragma GCC unroll 16
    for (int32_t t = 0; t < kSEGMENT; ++t)
    {
        int32_t const bit = statePos<0, N>(t);
        int32_t const w = (bit >> 5) % kW;
        int32_t const w1 = ((bit >> 5) + 1) % kW;
        int32_t const sh = bit & 31;
        auto const* cw = reinterpret_cast<__m256i const*>(base + w * wordStride);
        __m256i lo;
        __m256i hi;
        if (sh <= 16)
        {
            lo = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw), sh), mask);
            hi = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw + 1), sh), mask);
        }
        else
        {
            auto const* nw = reinterpret_cast<__m256i const*>(base + w1 * wordStride);
            lo = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw), sh),
                                      _mm256_slli_epi32(_mm256_loadu_si256(nw), 32 - sh)),
                mask);
            hi = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(_mm256_loadu_si256(cw + 1), sh),
                                      _mm256_slli_epi32(_mm256_loadu_si256(nw + 1), 32 - sh)),
                mask);
        }
        __m256 const p0 = instValues<codeOf(N)>(lo);
        __m256 const p1 = instValues<codeOf(N)>(hi);
#pragma GCC unroll 8
        for (int32_t s = 0; s < kSlots; ++s)
        {
            __m256i x0;
            __m256i x1;
            if (kNarrow)
            {
                x0 = _mm256_load_si256(reinterpret_cast<__m256i const*>(xd[s] + t * 8));
                x1 = x0;
            }
            else
            {
                __m256i const v = _mm256_load_si256(reinterpret_cast<__m256i const*>(xd[s] + t * 8));
                x0 = _mm256_unpacklo_epi16(v, v);
                x1 = _mm256_unpackhi_epi16(v, v);
            }
            acc[s][0] = _mm256_fmadd_ps(p0, pairX(x0), acc[s][0]);
            acc[s][1] = _mm256_fmadd_ps(p1, pairX(x1), acc[s][1]);
        }
    }
}

template <int32_t N, bool kNarrow, int32_t kSlots>
TRELLIS_CPU_TARGET void gemvSlotsInst(uint32_t const* values, float const* scales, int32_t cols, Slot const* slots,
    int32_t rowBegin, int32_t rowEnd, float* out, int32_t outStride)
{
    constexpr int32_t kWords = N / 32;
    int32_t const segments = cols / kSEGMENT;
    float const norm = std::sqrt(static_cast<float>(cols));
    int32_t const* xd[kSlots];
    float mulQ[kSlots];
    float* outOf[kSlots];
    for (int32_t s = 0; s < kSlots; ++s)
    {
        xd[s] = slots[s].xd;
        mulQ[s] = slots[s].q * norm;
        outOf[s] = out + static_cast<int64_t>(slots[s].row) * outStride;
    }
    __m256 acc[kSlots][2];
    if (!kNarrow)
    {
        for (int32_t row = rowBegin; row < rowEnd; ++row)
        {
            uint32_t const* base = values + (static_cast<int64_t>(row >> 2) * kWords * 4 + (row & 3)) * segments;
            unitDotInst<N, kNarrow, kSlots>(base, 4 * segments, xd, acc);
            for (int32_t s = 0; s < kSlots; ++s)
            {
                __m256 const f = _mm256_add_ps(acc[s][0], acc[s][1]);
                outOf[s][row] += hsumPs(f) * mulQ[s] * scales[row];
            }
        }
        return;
    }
    for (int32_t group = rowBegin >> 2; group < (rowEnd >> 2); ++group)
    {
        uint32_t const* base = values + static_cast<int64_t>(group) * kWords * 4 * segments;
        unitDotInst<N, kNarrow, kSlots>(base, 4 * segments, xd, acc);
        int32_t const row = group * 4;
        for (int32_t s = 0; s < kSlots; ++s)
        {
            alignas(32) float l0[8];
            alignas(32) float l1[8];
            _mm256_store_ps(l0, acc[s][0]);
            _mm256_store_ps(l1, acc[s][1]);
            float const parts[4] = {l0[0] + l0[1] + l0[2] + l0[3], l0[4] + l0[5] + l0[6] + l0[7],
                l1[0] + l1[1] + l1[2] + l1[3], l1[4] + l1[5] + l1[6] + l1[7]};
            for (int32_t i = 0; i < 4; ++i)
            {
                outOf[s][row + i] += parts[i] * mulQ[s] * scales[row + i];
            }
        }
    }
}

template <int32_t N, bool kNarrow>
void gemvAllInst(uint32_t const* values, float const* scales, int32_t cols, Prepared const& in, int32_t rowBegin,
    int32_t rowEnd, float* out, int32_t outStride)
{
    for (int32_t s0 = 0; s0 < in.slots; s0 += 4)
    {
        Slot const* slots = in.slot + s0;
        switch (std::min(4, in.slots - s0))
        {
        case 1: gemvSlotsInst<N, kNarrow, 1>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        case 2: gemvSlotsInst<N, kNarrow, 2>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        case 3: gemvSlotsInst<N, kNarrow, 3>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        default: gemvSlotsInst<N, kNarrow, 4>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        }
    }
}

template <int32_t K, int32_t N, bool kNarrow>
void gemvAll(uint32_t const* values, float const* scales, int32_t cols, Prepared const& in, int32_t rowBegin,
    int32_t rowEnd, float* out, int32_t outStride)
{
    // At most four activation rows per pass over the weights: more spill the AVX2 accumulators.
    for (int32_t s0 = 0; s0 < in.slots; s0 += 4)
    {
        Slot const* slots = in.slot + s0;
        switch (std::min(4, in.slots - s0))
        {
        case 1: gemvSlots<K, N, kNarrow, 1>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        case 2: gemvSlots<K, N, kNarrow, 2>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        case 3: gemvSlots<K, N, kNarrow, 3>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        default: gemvSlots<K, N, kNarrow, 4>(values, scales, cols, slots, rowBegin, rowEnd, out, outStride); break;
        }
    }
}

TRELLIS_CPU_TARGET float absMax(float const* x, int32_t cols)
{
    __m256 const signBit = _mm256_set1_ps(-0.0F);
    __m256 m = _mm256_setzero_ps();
    for (int32_t i = 0; i < cols; i += 8)
    {
        m = _mm256_max_ps(m, _mm256_andnot_ps(signBit, _mm256_loadu_ps(x + i)));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, m);
    return *std::max_element(lanes, lanes + 8);
}

//! out[i] = clamp(round-to-nearest-even(x[i] * inverseStep), +-limit), with the zero count and the sum.
TRELLIS_CPU_TARGET void quantize(
    float const* x, int32_t cols, float inverseStep, int32_t limit, int32_t* out, int32_t& zeros, int32_t& sum)
{
    __m256 const r = _mm256_set1_ps(inverseStep);
    __m256i const lo = _mm256_set1_epi32(-limit);
    __m256i const hi = _mm256_set1_epi32(limit);
    __m256i vsum = _mm256_setzero_si256();
    __m256i vzero = _mm256_setzero_si256();
    for (int32_t i = 0; i < cols; i += 8)
    {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), r));
        v = _mm256_min_epi32(hi, _mm256_max_epi32(lo, v));
        vsum = _mm256_add_epi32(vsum, v);
        vzero = _mm256_sub_epi32(vzero, _mm256_cmpeq_epi32(v, _mm256_setzero_si256()));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), v);
    }
    zeros = hsum(vzero);
    sum = hsum(vsum);
}

void storeSlot(int32_t const* x8, int32_t cols, int32_t* xd)
{
    if (cols == 2048)
    {
        // Per state: segments 0-3, 8-11, 4-7, 12-15 as int16, so vpunpck{l,h}wd give segments 0-7 and 8-15.
        static constexpr int32_t kOrder[16] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};
        auto* x16 = reinterpret_cast<int16_t*>(xd);
        for (int32_t t = 0; t < kSEGMENT; ++t)
        {
            for (int32_t j = 0; j < 16; ++j)
            {
                x16[t * 16 + j] = static_cast<int16_t>(x8[kOrder[j] * kSEGMENT + t]);
            }
        }
        return;
    }
    // 512 wide: (x, x) int16 pairs, xd[t][j] = x[(j % 4) * 128 + t].
    for (int32_t t = 0; t < kSEGMENT; ++t)
    {
        for (int32_t j = 0; j < 8; ++j)
        {
            uint32_t const v = static_cast<uint16_t>(static_cast<int16_t>(x8[(j & 3) * kSEGMENT + t]));
            xd[t * 8 + j] = static_cast<int32_t>(v | (v << 16));
        }
    }
}

bool const kSupported
    = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
} // namespace

bool supported()
{
    return kSupported;
}

int32_t prepareRow(float const* x, int32_t cols, int32_t outRow, int32_t* storage, Slot* out)
{
    if (cols != 2048 && cols != 512)
    {
        throw std::invalid_argument("trellis_cpu::prepareRow: rows must be 2048 or 512 wide");
    }
    alignas(32) int32_t x8[2048];
    float const amax = absMax(x, cols);
    float const q = amax > 0.0F ? amax / 127.0F : 1.0F;
    int32_t zeros = 0;
    int32_t sum = 0;
    quantize(x, cols, 1.0F / q, 127, x8, zeros, sum);
    if (zeros * kWIDE_ZERO_DIV <= cols)
    {
        storeSlot(x8, cols, storage);
        out[0] = {storage, q, sum, outRow};
        return 1;
    }
    // Wide row: the value in steps of amax / kWIDE_LEVELS as a high part (steps of 128) and the remainder.
    alignas(32) int32_t x8lo[2048];
    float const qw = amax / kWIDE_LEVELS;
    int32_t sumHi = 0;
    int32_t sumLo = 0;
    int32_t unusedZeros = 0;
    int32_t unusedSum = 0;
    quantize(x, cols, 1.0F / qw, kWIDE_LEVELS, x8lo, unusedZeros, unusedSum);
    for (int32_t i = 0; i < cols; ++i)
    {
        int32_t const v = x8lo[i];
        x8[i] = (v + 64) >> 7;
        x8lo[i] = v - x8[i] * 128;
        sumHi += x8[i];
        sumLo += x8lo[i];
    }
    storeSlot(x8, cols, storage);
    storeSlot(x8lo, cols, storage + kSLOT_WORDS);
    out[0] = {storage, qw * 128.0F, sumHi, outRow};
    out[1] = {storage + kSLOT_WORDS, qw, sumLo, outRow};
    return 2;
}

void gemv(uint32_t const* values, float const* scales, int32_t bits, int32_t cols, Prepared const& prepared,
    int32_t rowBegin, int32_t rowEnd, float* out, int32_t outStride)
{
    bool const narrow = cols == 512;
#define TRELLIS_CPU_CASE(B, K, N)                                                                                    \
    case B:                                                                                                            \
        narrow ? gemvAll<K, N, true>(values, scales, cols, prepared, rowBegin, rowEnd, out, outStride)                \
               : gemvAll<K, N, false>(values, scales, cols, prepared, rowBegin, rowEnd, out, outStride);              \
        break;
    switch (bits)
    {
        TRELLIS_CPU_CASE(2, 2, 0)
        TRELLIS_CPU_CASE(3, 3, 0)
        TRELLIS_CPU_CASE(4, 4, 0)
        TRELLIS_CPU_CASE(6, 6, 0)
        // fmt2 tail-biting segments of `bits` bits
        TRELLIS_CPU_CASE(192, 0, 192)
        TRELLIS_CPU_CASE(256, 0, 256)
        TRELLIS_CPU_CASE(320, 0, 320)
        TRELLIS_CPU_CASE(384, 0, 384)
        TRELLIS_CPU_CASE(448, 0, 448)
        TRELLIS_CPU_CASE(512, 0, 512)
        TRELLIS_CPU_CASE(640, 0, 640)
        TRELLIS_CPU_CASE(768, 0, 768)
        // mul1 at rate codes 8 / 9 (7 / 8 bits, extended records); no 3INST CPU kernel above 7
        TRELLIS_CPU_CASE(896, 0, 896)
        TRELLIS_CPU_CASE(1024, 0, 1024)
#undef TRELLIS_CPU_CASE
#define TRELLIS_CPU_INST(N)                                                                                            \
    case kINST + N:                                                                                                    \
        narrow ? gemvAllInst<N, true>(values, scales, cols, prepared, rowBegin, rowEnd, out, outStride)                \
               : gemvAllInst<N, false>(values, scales, cols, prepared, rowBegin, rowEnd, out, outStride);              \
        break;
        // fmt2 3INST parts (rate codes up to the store's highest)
        TRELLIS_CPU_INST(192)
        TRELLIS_CPU_INST(256)
        TRELLIS_CPU_INST(320)
        TRELLIS_CPU_INST(384)
        TRELLIS_CPU_INST(448)
        TRELLIS_CPU_INST(512)
        TRELLIS_CPU_INST(640)
        TRELLIS_CPU_INST(768)
#undef TRELLIS_CPU_INST
    default:
        throw std::invalid_argument(
            "trellis_cpu::gemv: bits must be 2, 3, 4, 6, an fmt2 segment size or kINST + one");
    }
}

TRELLIS_CPU_TARGET void rotate(float* v, int8_t const* sign, int32_t n)
{
    // Strides 1, 2 and 4 inside each 8-float register (swap, then add / subtract by lane), larger ones across
    // registers; the sign multiply and the 1 / sqrt(n) scale ride along the first and last passes.
    float const norm = 1.0F / std::sqrt(static_cast<float>(n));
    for (int32_t i = 0; i < n; i += 8)
    {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(v + i),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(sign + i)))));
        __m256 s = _mm256_permute_ps(x, 0xB1);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xAA);
        s = _mm256_permute_ps(x, 0x4E);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xCC);
        s = _mm256_permute2f128_ps(x, x, 1);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xF0);
        _mm256_storeu_ps(v + i, x);
    }
    for (int32_t h = 8; h < n; h <<= 1)
    {
        for (int32_t i = 0; i < n; i += 2 * h)
        {
            for (int32_t j = i; j < i + h; j += 8)
            {
                __m256 const a = _mm256_loadu_ps(v + j);
                __m256 const b = _mm256_loadu_ps(v + j + h);
                _mm256_storeu_ps(v + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, b));
            }
        }
    }
    __m256 const scale = _mm256_set1_ps(norm);
    for (int32_t i = 0; i < n; i += 8)
    {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), scale));
    }
}
#else
bool supported()
{
    return false;
}

int32_t prepareRow(float const*, int32_t, int32_t, int32_t*, Slot*)
{
    throw std::runtime_error("trellis_cpu: no CPU implementation on this architecture");
}

void gemv(uint32_t const*, float const*, int32_t, int32_t, Prepared const&, int32_t, int32_t, float*, int32_t)
{
    throw std::runtime_error("trellis_cpu: no CPU implementation on this architecture");
}

void rotate(float*, int8_t const*, int32_t)
{
    throw std::runtime_error("trellis_cpu: no CPU implementation on this architecture");
}
#endif

} // namespace trellis_cpu
} // namespace micrinf

// C ABI for the Rust CPU expert runner (src/cpu_experts.rs)
extern "C"
{
    int micrinf_trellis_supported()
    {
        return micrinf::trellis_cpu::supported() ? 1 : 0;
    }
    int micrinf_trellis_prepare_row(float const* x, int cols, int out_row, int32_t* storage, micrinf::trellis_cpu::Slot* out)
    {
        return micrinf::trellis_cpu::prepareRow(x, cols, out_row, storage, out);
    }
    void micrinf_trellis_gemv(uint32_t const* values, float const* scales, int bits, int cols,
        micrinf::trellis_cpu::Prepared const* prepared, int row_begin, int row_end, float* out, int out_stride)
    {
        micrinf::trellis_cpu::gemv(values, scales, bits, cols, *prepared, row_begin, row_end, out, out_stride);
    }
    void micrinf_trellis_rotate(float* v, int8_t const* sign, int n)
    {
        micrinf::trellis_cpu::rotate(v, sign, n);
    }
    //! The store's 3INST constants: consts[8][4] (MULT, ADD, MASK, XOR per rate code).
    void micrinf_trellis_set_inst3(uint32_t const* consts)
    {
        for (int c = 0; c < 8; ++c)
            for (int i = 0; i < 4; ++i)
                micrinf::trellis_cpu::gInst3[c][i] = consts[4 * c + i];
    }
}
