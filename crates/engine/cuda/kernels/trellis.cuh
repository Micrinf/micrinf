// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Routed-expert row kernels for every record format of the expert store (FP16, INT8 g128, INT4 asymmetric g64,
// trellis 4 / 6 / 3 / 2-bit rows4), the mul1 trellis codebook (ExLlamaV3's, see NOTICE) and the orthonormal Hadamard
// rotations (from the Micrinf authors' own offload-MoE kernels).
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// (global namespace: the engine finds them by name, cuModuleGetGlobal)
//! The store's 3INST table (store.json inst3, uploaded by the engine): per rate code (MULT, ADD, MASK, XOR) and the
//! highest 3INST rate code (codes 0..9: fmt2 spec 8.2 adds 8 / 9 = 7 / 8 bits); QTIP's constants at codes 0..4 without a
//! table.
__constant__ uint4 c_inst3[10] = {{89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}};
__constant__ int c_inst3_max = 4; // tr::kINST_MAX_CODE

namespace tr
{
constexpr int kROWS_PER_WARP = 4;
constexpr int kTRELLIS_SEGMENT = 128;
constexpr int kTRELLIS_WORDS = 17;

enum Format : int32_t
{
    kFP16 = 0,
    kINT8 = 1,
    kTRELLIS = 2,
    kTRELLIS6 = 3,
    kINT4 = 4,
    kTRELLIS3 = 5,
    kTRELLIS2 = 6,
    //! fmt2 records: 64 + 8 c_gu + c_dn, tail-biting segments of tbBits(c) bits per part
    kTB_FIRST = 64,
    kTB_LAST = 127,
    //! fmt2 records with the 3INST codebook on their parts of rate code c <= kINST_MAX_CODE (mul1 above): 192 + 8 c_gu
    //! + c_dn, the layout of 64..127
    kINST_FIRST = 192,
    kINST_LAST = 255,
    //! extended fmt2 records (spec 8.2): 256 + 16 c_gu + c_dn, rate codes 0..9, 3INST parts up to the store's highest
    //! 3INST code (mul1 above), the layout of 64..127 with the parts' sizes
    kEXT_FIRST = 256,
    kEXT_LAST = 511,
    //! part formats (partFormat): 64 + c (mul1 tail-biting segments of rate code c), 192 + c (3INST)
};
//! Rate codes of the fmt2 parts (tbBits): 0..9.
constexpr int kTB_CODES = 10;
//! Highest rate code of a 3INST part without a store table (3.5 bits per weight): records 192..255 use mul1 above.
constexpr int kINST_MAX_CODE = 4;
//! Slot classes of the Offload pools (record formats 0..6 are classes 0..6; fmt2 records are grouped by size).
constexpr int kFORMATS = 32;
//! Bits per 128-weight segment of fmt2 rate code c (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 bits per weight).
__host__ __device__ __forceinline__ constexpr int tbBits(int c)
{
    return c == 0 ? 192 : c == 1 ? 256 : c == 2 ? 320 : c == 3 ? 384 : c == 4 ? 448 : c == 5 ? 512 : c == 6 ? 640 : c == 7 ? 768
        : c == 8 ? 896 : 1024;
}
__host__ __device__ __forceinline__ constexpr bool isTB(int32_t f)
{
    return (f >= kTB_FIRST && f <= kTB_LAST) || (f >= kINST_FIRST && f <= kINST_LAST) || (f >= kEXT_FIRST && f <= kEXT_LAST);
}
//! Rate code of the gate_up / down part of an fmt2 record (64..127, 192..255: 3-bit codes; 256..511: 4-bit codes).
__host__ __device__ __forceinline__ constexpr int32_t tbPartCode(int32_t f, bool down)
{
    return f >= kEXT_FIRST ? (down ? f & 15 : (f >> 4) & 15) : (down ? f & 7 : (f >> 3) & 7);
}
//! A 3INST part format (partFormat of a record 192..255 at a rate code <= the store's highest 3INST code).
__host__ __device__ __forceinline__ constexpr bool isInstPart(int32_t pf)
{
    return pf >= kINST_FIRST;
}
//! Part format of a record format (gate_up when !down): the record format itself (0..6), or for fmt2 records 64 + c
//! (mul1) or 192 + c (3INST) with c the part's rate code.
__host__ __device__ __forceinline__ int32_t partFormat(int32_t f, bool down)
{
    if (!isTB(f))
        return f;
    int32_t const c = tbPartCode(f, down);
#ifdef __CUDA_ARCH__
    int32_t const instMax = c_inst3_max;
#else
    int32_t const instMax = kINST_MAX_CODE;
#endif
    return (f >= kINST_FIRST && c <= instMax ? kINST_FIRST : kTB_FIRST) + c;
}
//! Rate code of a segment size (tbBits inverse).
__host__ __device__ __forceinline__ constexpr int tbCodeOf(int n)
{
    return n == 192 ? 0 : n == 256 ? 1 : n == 320 ? 2 : n == 384 ? 3 : n == 448 ? 4 : n == 512 ? 5 : n == 640 ? 6 : n == 768 ? 7
        : n == 896 ? 8 : 9;
}
//! Rate code of an fmt2 part format (64 + c or 192 + c).
__host__ __device__ __forceinline__ constexpr int32_t tbCode(int32_t pf)
{
    return pf - (pf >= kINST_FIRST ? kINST_FIRST : kTB_FIRST);
}

//! Trellis record formats: the 4-bit one (kTRELLIS, its own nibble kernels), the K-bit ones (6 / 3 / 2) and fmt2.
__host__ __device__ __forceinline__ constexpr bool isTrellis(int32_t f)
{
    return f == kTRELLIS || f == kTRELLIS6 || f == kTRELLIS3 || f == kTRELLIS2 || isTB(f);
}

//! fmt2: bit offset of state t in an N-bit tail-biting segment, p_t = floor((t + 1) N / 128) - floor(N / 128).
//! p_(64 h + t) = h N / 2 + p_t and p_(32 q + t) = q N / 4 + p_t (N / 4 is a whole number of bits).
template <int32_t N>
__host__ __device__ __forceinline__ constexpr int32_t tbPos(int32_t t)
{
    return ((t + 1) * N) / 128 - N / 128;
}

__device__ __forceinline__ float warpSum(float value)
{
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

//! Index of word w of segment seg of row `row` in a trellis projection: rows are interleaved in groups of four per
//! word, [rows / 4][words][4][segments], so the lanes of a warp that read the same word of four rows touch one run.
__device__ __forceinline__ int64_t trellisWord(int32_t row, int32_t w, int32_t seg, int32_t words, int32_t segments)
{
    return ((int64_t(row >> 2) * words + w) * 4 + (row & 3)) * segments + seg;
}

//! mul1 codebook values (raw, FP16) of two 16-bit states: fp16(1024 + bytesum(s * 0x83DCD12D)) * 0x1EEE + 0xC931.
__device__ __forceinline__ half2 mul1Pair(uint32_t s0, uint32_t s1)
{
    // dp4a adds the FP16 exponent bits 0x6400 (1024.0) to the byte sum, which stays below 0x400.
    uint32_t const b0 = __dp4a(s0 * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t const b1 = __dp4a(s1 * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t const h = __byte_perm(b0, b1, 0x5410);
    uint32_t const kInv = 0x1eee1eeeu;
    uint32_t const kBias = 0xc931c931u;
    return __hfma2(*reinterpret_cast<half2 const*>(&h), *reinterpret_cast<half2 const*>(&kInv),
        *reinterpret_cast<half2 const*>(&kBias));
}

//! 3INST codebook values (raw, FP16) of two 16-bit states with the constants k = (MULT, ADD, MASK, XOR) of the part's
//! rate code (c_inst3): m = ((s * MULT + ADD) & MASK) ^ XOR, value = lo + hi of m's two FP16 halves, one FP16 addition
//! (round to nearest even). Per state one IMAD and one LOP3 (mask and xor in registers), per pair two PRMT and a HADD2.
__device__ __forceinline__ uint32_t instM(uint32_t s, uint4 k)
{
    uint32_t m;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(m) : "r"(s * k.x + k.y), "r"(k.z), "r"(k.w));
    return m;
}
__device__ __forceinline__ half2 instPairK(uint32_t s0, uint32_t s1, uint4 k)
{
    uint32_t const m0 = instM(s0, k);
    uint32_t const m1 = instM(s1, k);
    uint32_t const lo = __byte_perm(m0, m1, 0x5410);
    uint32_t const hi = __byte_perm(m0, m1, 0x7632);
    return __hadd2(*reinterpret_cast<half2 const*>(&lo), *reinterpret_cast<half2 const*>(&hi));
}
//! 3INST values of rate code C's parts (the store's constants for C).
template <int C>
__device__ __forceinline__ half2 instPair(uint32_t s0, uint32_t s1)
{
    return instPairK(s0, s1, c_inst3[C]);
}

//! Codebook values of two states of an N-bit segment: mul1, or 3INST when kINST.
template <bool kINST, int N>
__device__ __forceinline__ half2 cbPair(uint32_t s0, uint32_t s1)
{
    return kINST ? instPair<tbCodeOf(N)>(s0, s1) : mul1Pair(s0, s1);
}

//! Shared-memory pair index of activation elements (2p, 2p + 1) for trellis rows: 64 pairs per segment plus one pad.
__device__ __forceinline__ int32_t trellisPairPad(int32_t p)
{
    return p + (p >> 6);
}

//! 32-bit words of one segment with K bits per step: a 16-bit first state and 127 K-bit symbols.
template <int32_t K>
constexpr int32_t trellisWordsK()
{
    return (127 * K + 16 + 31) / 32;
}

//! Dot products of 4 consecutive 4-bit trellis rows (row0..row0+3) with NR orthonormally rotated activations held as
//! FP16 pairs (trellisPairPad layout; activation j at pairs + j pstride). The segment count is fixed at compile time:
//! every lane's tasks are unrolled and all their words are loaded before any decoding; each decoded weight pair is
//! used for all NR activations (per activation the arithmetic of NR = 1). The record scales carry 1 / sqrt(cols) for
//! an unnormalized rotation, hence the sqrt(cols). acc[j][r] is the full (warp-summed) result for every lane.
template <int32_t kSegments, int32_t NR = 1>
__device__ __forceinline__ void trellisRowsDotFixed(uint8_t const* values, float const* scales, int32_t row0,
    half2 const* pairs, int32_t pstride, int32_t lane, float (&acc)[NR][4])
{
    constexpr int32_t kTasks = 8 * kSegments / 32;
    static_assert(kTasks >= 1 && 8 * kSegments % 32 == 0, "segments per row must be a multiple of 4");
    uint32_t word[kTasks][9];
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        uint32_t const* w = reinterpret_cast<uint32_t const*>(values)
            + trellisWord(row0 + r, 8 * half_, seg, kTRELLIS_WORDS, kSegments);
#pragma unroll
        for (int32_t i = 0; i < 9; ++i)
        {
            word[k][i] = __ldg(w + i * 4 * kSegments);
        }
    }
    float part[NR][4] = {};
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        half2 const* x = pairs + seg * (kTRELLIS_SEGMENT / 2 + 1) + 32 * half_;
        float sum[NR] = {};
#pragma unroll
        for (int32_t wi = 0; wi < 8; ++wi)
        {
            half2 a2[NR];
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
                a2[n] = __float2half2_rn(0.0F);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                uint32_t const s0 = __funnelshift_r(word[k][wi], word[k][wi + 1], 8 * j) & 0xffffu;
                uint32_t const s1 = __funnelshift_r(word[k][wi], word[k][wi + 1], 8 * j + 4) & 0xffffu;
                half2 const wv = mul1Pair(s0, s1);
#pragma unroll
                for (int32_t n = 0; n < NR; ++n)
                    a2[n] = __hfma2(wv, x[n * pstride + 4 * wi + j], a2[n]);
            }
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
            {
                float2 const f = __half22float2(a2[n]);
                sum[n] += f.x + f.y;
            }
        }
#pragma unroll
        for (int32_t n = 0; n < NR; ++n)
#pragma unroll
            for (int32_t rr = 0; rr < 4; ++rr)
            {
                part[n][rr] += rr == r ? sum[n] : 0.0F;
            }
    }
    float const norm = sqrtf(float(kSegments * kTRELLIS_SEGMENT));
#pragma unroll
    for (int32_t n = 0; n < NR; ++n)
#pragma unroll
        for (int32_t rr = 0; rr < 4; ++rr)
        {
            acc[n][rr] = warpSum(part[n][rr]) * scales[row0 + rr] * norm;
        }
}

//! trellisRowsDotFixed for K-bit steps (K = 6, 3, 2): state t of a segment is bits K t .. K t + 15 of its stream. A
//! task decodes half a segment (states 64 h .. 64 h + 63), whose bits start at word 2 K h; the 16-bit window of a state
//! may span two words (funnel shift), and the words past the segment's last one read as zero.
template <int32_t K, int32_t kSegments, int32_t NR = 1>
__device__ __forceinline__ void trellisRowsDotKFixed(uint8_t const* values, float const* scales, int32_t row0,
    half2 const* pairs, int32_t pstride, int32_t lane, float (&acc)[NR][4])
{
    constexpr int32_t kWords = trellisWordsK<K>();
    constexpr int32_t kHalfWords = (63 * K + 16 + 31) / 32 + 1;
    constexpr int32_t kTasks = 8 * kSegments / 32;
    uint32_t word[kTasks][kHalfWords];
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        uint32_t const* w = reinterpret_cast<uint32_t const*>(values) + trellisWord(row0 + r, 0, seg, kWords, kSegments);
        int32_t const base = 2 * K * half_;
#pragma unroll
        for (int32_t i = 0; i < kHalfWords; ++i)
        {
            word[k][i] = base + i < kWords ? __ldg(w + (base + i) * 4 * kSegments) : 0u;
        }
    }
    float part[NR][4] = {};
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        half2 const* x = pairs + seg * (kTRELLIS_SEGMENT / 2 + 1) + 32 * half_;
        float sum[NR] = {};
#pragma unroll
        for (int32_t q = 0; q < 8; ++q)
        {
            half2 a2[NR];
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
                a2[n] = __float2half2_rn(0.0F);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                int32_t const b0 = K * (8 * q + 2 * j);
                int32_t const b1 = b0 + K;
                uint32_t const s0 = __funnelshift_r(word[k][b0 / 32], word[k][b0 / 32 + 1], b0 % 32) & 0xffffu;
                uint32_t const s1 = __funnelshift_r(word[k][b1 / 32], word[k][b1 / 32 + 1], b1 % 32) & 0xffffu;
                half2 const wv = mul1Pair(s0, s1);
#pragma unroll
                for (int32_t n = 0; n < NR; ++n)
                    a2[n] = __hfma2(wv, x[n * pstride + 4 * q + j], a2[n]);
            }
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
            {
                float2 const f = __half22float2(a2[n]);
                sum[n] += f.x + f.y;
            }
        }
#pragma unroll
        for (int32_t n = 0; n < NR; ++n)
#pragma unroll
            for (int32_t rr = 0; rr < 4; ++rr)
            {
                part[n][rr] += rr == r ? sum[n] : 0.0F;
            }
    }
    float const norm = sqrtf(float(kSegments * kTRELLIS_SEGMENT));
#pragma unroll
    for (int32_t n = 0; n < NR; ++n)
#pragma unroll
        for (int32_t rr = 0; rr < 4; ++rr)
        {
            acc[n][rr] = warpSum(part[n][rr]) * scales[row0 + rr] * norm;
        }
}

//! trellisRowsDotKFixed for the fmt2 tail-biting segments of N bits (N / 32 words, no first state, no padding;
//! codebook mul1, or 3INST when kINST):
//! state t is the cyclic 16-bit window at bit tbPos<N>(t). A task decodes half a segment, whose windows start at
//! word N / 64 h; the window offsets inside the half are compile-time constants, and the words wrap modulo N / 32.
template <int32_t N, int32_t kSegments, int32_t NR = 1, bool kINST = false>
__device__ __forceinline__ void trellisRowsDotTBFixed(uint8_t const* values, float const* scales, int32_t row0,
    half2 const* pairs, int32_t pstride, int32_t lane, float (&acc)[NR][4])
{
    constexpr int32_t kWords = N / 32;
    constexpr int32_t kHalfWords = tbPos<N>(63) / 32 + 2;
    constexpr int32_t kTasks = 8 * kSegments / 32;
    uint32_t word[kTasks][kHalfWords];
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        uint32_t const* w = reinterpret_cast<uint32_t const*>(values) + trellisWord(row0 + r, 0, seg, kWords, kSegments);
        int32_t const base = half_ * (N / 64);
#pragma unroll
        for (int32_t i = 0; i < kHalfWords; ++i)
        {
            int32_t wi = base + i;
            wi = wi >= kWords ? wi - kWords : wi;
            word[k][i] = __ldg(w + wi * 4 * kSegments);
        }
    }
    float part[NR][4] = {};
#pragma unroll
    for (int32_t k = 0; k < kTasks; ++k)
    {
        int32_t const task = lane + 32 * k;
        int32_t const half_ = task / (4 * kSegments);
        int32_t const r = (task % (4 * kSegments)) / kSegments;
        int32_t const seg = task % kSegments;
        half2 const* x = pairs + seg * (kTRELLIS_SEGMENT / 2 + 1) + 32 * half_;
        float sum[NR] = {};
#pragma unroll
        for (int32_t q = 0; q < 8; ++q)
        {
            half2 a2[NR];
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
                a2[n] = __float2half2_rn(0.0F);
#pragma unroll
            for (int32_t j = 0; j < 4; ++j)
            {
                int32_t const b0 = tbPos<N>(8 * q + 2 * j);
                int32_t const b1 = tbPos<N>(8 * q + 2 * j + 1);
                uint32_t const s0 = __funnelshift_r(word[k][b0 / 32], word[k][b0 / 32 + 1], b0 % 32) & 0xffffu;
                uint32_t const s1 = __funnelshift_r(word[k][b1 / 32], word[k][b1 / 32 + 1], b1 % 32) & 0xffffu;
                half2 const wv = cbPair<kINST, N>(s0, s1);
#pragma unroll
                for (int32_t n = 0; n < NR; ++n)
                    a2[n] = __hfma2(wv, x[n * pstride + 4 * q + j], a2[n]);
            }
#pragma unroll
            for (int32_t n = 0; n < NR; ++n)
            {
                float2 const f = __half22float2(a2[n]);
                sum[n] += f.x + f.y;
            }
        }
#pragma unroll
        for (int32_t n = 0; n < NR; ++n)
#pragma unroll
            for (int32_t rr = 0; rr < 4; ++rr)
            {
                part[n][rr] += rr == r ? sum[n] : 0.0F;
            }
    }
    float const norm = sqrtf(float(kSegments * kTRELLIS_SEGMENT));
#pragma unroll
    for (int32_t n = 0; n < NR; ++n)
#pragma unroll
        for (int32_t rr = 0; rr < 4; ++rr)
        {
            acc[n][rr] = warpSum(part[n][rr]) * scales[row0 + rr] * norm;
        }
}

//! Dot products of 4 consecutive rows (FP16 / INT8 g128 / INT4 asymmetric g64) with NR float activations in shared
//! memory (activation j at activation + j astride); acc[j][r] warp-summed. Each lane covers 16 / 32 / 8 inputs per
//! step, inside one scale group; per activation the arithmetic of NR = 1.
template <int32_t kFormat, int32_t NR = 1>
__device__ __forceinline__ void rowsDot(uint8_t const* values, half const* scales, int32_t row0, int32_t cols,
    float const* activation, int32_t astride, int32_t lane, float (&acc)[NR][4])
{
    constexpr int32_t kElems = kFormat == kINT8 ? 16 : (kFormat == kINT4 ? 32 : 8);
    int64_t const rowBytes = kFormat == kINT8 ? int64_t(cols) : (kFormat == kINT4 ? int64_t(cols) / 2 : int64_t(cols) * 2);
    for (int32_t chunk = lane; chunk < cols / kElems; chunk += 32)
    {
        uint4 packed[4];
#pragma unroll
        for (int32_t r = 0; r < 4; ++r)
        {
            packed[r] = __ldg(reinterpret_cast<uint4 const*>(values + (row0 + r) * rowBytes) + chunk);
        }
#pragma unroll
        for (int32_t n = 0; n < NR; ++n)
        {
            float x[kElems];
            auto const* x4 = reinterpret_cast<float4 const*>(activation + n * astride + chunk * kElems);
#pragma unroll
            for (int32_t i = 0; i < kElems / 4; ++i)
            {
                float4 const v = x4[i];
                x[4 * i] = v.x;
                x[4 * i + 1] = v.y;
                x[4 * i + 2] = v.z;
                x[4 * i + 3] = v.w;
            }
            if constexpr (kFormat == kINT8)
            {
                int32_t const group = (chunk * kElems) / 128;
#pragma unroll
                for (int32_t r = 0; r < 4; ++r)
                {
                    int8_t const* q = reinterpret_cast<int8_t const*>(&packed[r]);
                    float dot = 0.0F;
#pragma unroll
                    for (int32_t i = 0; i < kElems; ++i)
                    {
                        dot += float(q[i]) * x[i];
                    }
                    acc[n][r] += dot * __half2float(scales[(row0 + r) * int64_t(cols / 128) + group]);
                }
            }
            else if constexpr (kFormat == kINT4)
            {
                float sumX = 0.0F;
#pragma unroll
                for (int32_t i = 0; i < kElems; ++i)
                {
                    sumX += x[i];
                }
                int32_t const group = (chunk * kElems) / 64;
                auto const* params = reinterpret_cast<half2 const*>(scales);
#pragma unroll
                for (int32_t r = 0; r < 4; ++r)
                {
                    uint8_t const* q = reinterpret_cast<uint8_t const*>(&packed[r]);
                    float dot = 0.0F;
#pragma unroll
                    for (int32_t i = 0; i < 16; ++i)
                    {
                        dot += float(q[i] & 15) * x[2 * i] + float(q[i] >> 4) * x[2 * i + 1];
                    }
                    float2 const sm = __half22float2(params[(row0 + r) * int64_t(cols / 64) + group]);
                    acc[n][r] += dot * sm.x + sumX * sm.y;
                }
            }
            else
            {
#pragma unroll
                for (int32_t r = 0; r < 4; ++r)
                {
                    half2 const* h = reinterpret_cast<half2 const*>(&packed[r]);
#pragma unroll
                    for (int32_t i = 0; i < 4; ++i)
                    {
                        float2 const w = __half22float2(h[i]);
                        acc[n][r] += w.x * x[2 * i] + w.y * x[2 * i + 1];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int32_t n = 0; n < NR; ++n)
#pragma unroll
        for (int32_t r = 0; r < 4; ++r)
        {
            acc[n][r] = warpSum(acc[n][r]);
        }
}

//! Orthonormal Hadamard transform of one row of N values spread over N / 8 consecutive threads (8 per thread):
//! strides 1-4 in registers, 8-128 through shuffles, and the strides across warps through one shared-memory exchange
//! (an (N / 256)-point transform over the warp index). @p scratch holds N floats for this row.
template <int32_t N>
__device__ __forceinline__ void groupRotate(float (&v)[8], float* scratch, int32_t t)
{
    constexpr int32_t kWarps = N / 256;
    int32_t const lane = t % 32;
#pragma unroll
    for (int32_t h = 1; h < 8; h *= 2)
    {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
        {
            if ((i & h) == 0)
            {
                float const a = v[i];
                float const b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int32_t b = 1; b < 32; b *= 2)
    {
        bool const upper = (lane & b) != 0;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
        {
            float const other = __shfl_xor_sync(0xffffffffu, v[i], b);
            v[i] = upper ? other - v[i] : v[i] + other;
        }
    }
    if constexpr (kWarps > 1)
    {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
        {
            scratch[t * 8 + i] = v[i];
        }
        __syncthreads();
        int32_t const warp = t / 32;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i)
        {
            float acc = 0.0F;
#pragma unroll
            for (int32_t w = 0; w < kWarps; ++w)
            {
                float const x = scratch[(w * 32 + lane) * 8 + i];
                acc += (__popc(w & warp) & 1) ? -x : x;
            }
            v[i] = acc;
        }
    }
    float const norm = rsqrtf(float(N));
#pragma unroll
    for (int32_t i = 0; i < 8; ++i)
    {
        v[i] *= norm;
    }
}
} // namespace tr
