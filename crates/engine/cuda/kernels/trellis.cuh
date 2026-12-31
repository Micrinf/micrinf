// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Routed-expert row kernels for the record formats of the expert store (FP16 and the fmt2 trellis records), the mul1
// trellis codebook (ExLlamaV3's, see NOTICE) and the orthonormal Hadamard rotations (from the Micrinf authors' own
// offload-MoE kernels).
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// (global namespace: the engine finds them by name, cuModuleGetGlobal)
//! The store's 3INST table (store.json inst3, uploaded by the engine): per rate code (MULT, ADD, MASK, XOR) and the
//! highest 3INST rate code (codes 0..11: fmt2 spec 8.2 adds 8 / 9 = 7 / 8 bits, 10 / 11 = 1.0 / 1.25 bits); QTIP's constants at codes 0..4 without a
//! table.
__constant__ uint4 c_inst3[12] = {{89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}, {89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u}};
__constant__ int c_inst3_max = 4; // tr::kINST_MAX_CODE

namespace tr
{
constexpr int kROWS_PER_WARP = 4;
constexpr int kTRELLIS_SEGMENT = 128;

enum Format : int32_t
{
    kFP16 = 0,
    //! fmt2 records: 64 + 8 c_gu + c_dn, tail-biting segments of tbBits(c) bits per part
    kTB_FIRST = 64,
    kTB_LAST = 127,
    //! part formats of the 3INST codebook start here (partFormat: 192 + the part's rate code c)
    kINST_FIRST = 192,
    //! extended fmt2 records (spec 8.2): 256 + 16 c_gu + c_dn, rate codes 0..11, 3INST parts up to the store's highest
    //! 3INST code (mul1 above), the layout of 64..127 with the parts' sizes
    kEXT_FIRST = 256,
    kEXT_LAST = 511,
    //! part formats (partFormat): 64 + c (mul1 tail-biting segments of rate code c), 192 + c (3INST)
};
//! Rate codes of the fmt2 parts (tbBits): 0..11 (10 / 11: 128 / 160 bits per segment, 1.0 / 1.25 bits per weight).
constexpr int kTB_CODES = 12;
//! Highest rate code of a 3INST part without a store table (3.5 bits per weight): records 256..511 use mul1 above.
constexpr int kINST_MAX_CODE = 4;
//! Slot classes of the Offload pools (record format 0 is class 0; fmt2 records are grouped by size from class 7 on).
constexpr int kFORMATS = 32;
//! Bits per 128-weight segment of fmt2 rate code c (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 bits per weight).
__host__ __device__ __forceinline__ constexpr int tbBits(int c)
{
    return c == 0 ? 192 : c == 1 ? 256 : c == 2 ? 320 : c == 3 ? 384 : c == 4 ? 448 : c == 5 ? 512 : c == 6 ? 640 : c == 7 ? 768
        : c == 8 ? 896 : c == 9 ? 1024 : c == 10 ? 128 : 160;
}
//! fmt2 record formats (64..127, 256..511) and the part formats of the 3INST parts (192 + rate code): the kernels ask
//! it of both a record's format and a part format.
__host__ __device__ __forceinline__ constexpr bool isTB(int32_t f)
{
    return (f >= kTB_FIRST && f <= kTB_LAST) || (f >= kINST_FIRST && f < kINST_FIRST + kTB_CODES)
        || (f >= kEXT_FIRST && f <= kEXT_LAST);
}
//! Rate code of the gate_up / down part of an fmt2 record (64..127: 3-bit codes; 256..511: 4-bit codes).
__host__ __device__ __forceinline__ constexpr int32_t tbPartCode(int32_t f, bool down)
{
    return f >= kEXT_FIRST ? (down ? f & 15 : (f >> 4) & 15) : (down ? f & 7 : (f >> 3) & 7);
}
//! A 3INST part format (partFormat of a record 256..511 at a rate code <= the store's highest 3INST code).
__host__ __device__ __forceinline__ constexpr bool isInstPart(int32_t pf)
{
    return pf >= kINST_FIRST;
}
//! Part format of a record format (gate_up when !down): the record format itself (0), or for fmt2 records 64 + c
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
        : n == 896 ? 8 : n == 1024 ? 9 : n == 128 ? 10 : 11;
}
//! Rate code of an fmt2 part format (64 + c or 192 + c).
__host__ __device__ __forceinline__ constexpr int32_t tbCode(int32_t pf)
{
    return pf - (pf >= kINST_FIRST ? kINST_FIRST : kTB_FIRST);
}

//! Trellis record formats: fmt2.
__host__ __device__ __forceinline__ constexpr bool isTrellis(int32_t f)
{
    return isTB(f);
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

//! SPT states t0 .. t0 + SPT - 1 (t0 a multiple of 8) of one fmt2 tail-biting segment of N bits. State t0 + i is the
//! window at bit t0 N / 128 + tbPos(i) (N is a multiple of 16, so t0 N / 128 is whole): fetch loads the words from that
//! bit's word (w: the segment's word 0), decode shifts them to the bit, so the window positions are compile-time
//! constants. The words wrap modulo N / 32 (at most once: the first word is below N / 32 and fewer than N / 32 follow).
//! Codebook mul1, or 3INST.
template <int N, int SPT>
struct TbStates
{
    static constexpr int kWords = N / 32;
    static constexpr int kNorm = tbPos<N>(SPT - 1) / 32 + 2;
    static_assert(kNorm <= kWords && SPT % 8 == 0, "at most one wrap, whole uint4 stores");
    uint32_t raw[kNorm + 1];
    __device__ __forceinline__ void fetch(const uint32_t* w, int segments, int t0)
    {
        const int first = (t0 / 8 * (N / 16)) >> 5;
#pragma unroll
        for (int i = 0; i <= kNorm; ++i)
        {
            int wi = first + i;
            wi = wi >= kWords ? wi - kWords : wi;
            raw[i] = __ldg(w + wi * 4 * segments);
        }
    }
    template <bool INST>
    __device__ __forceinline__ void decode(int t0, half* dst) const
    {
        const int sh = (t0 / 8 * (N / 16)) & 31;
        uint32_t word[kNorm];
#pragma unroll
        for (int i = 0; i < kNorm; ++i)
            word[i] = __funnelshift_r(raw[i], raw[i + 1], sh);
        half2 out[SPT / 2];
#pragma unroll
        for (int j = 0; j < SPT / 2; ++j)
        {
            const int b0 = tbPos<N>(2 * j), b1 = tbPos<N>(2 * j + 1);
            const uint32_t s0 = __funnelshift_r(word[b0 / 32], word[b0 / 32 + 1], b0 % 32) & 0xffffu;
            const uint32_t s1 = __funnelshift_r(word[b1 / 32], word[b1 / 32 + 1], b1 % 32) & 0xffffu;
            out[j] = cbPair<INST, N>(s0, s1);
        }
#pragma unroll
        for (int j = 0; j < SPT / 8; ++j)
            reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(out)[j];
    }
};
//! Shared-memory pair index of activation elements (2p, 2p + 1) for trellis rows: 64 pairs per segment plus one pad.
__device__ __forceinline__ int32_t trellisPairPad(int32_t p)
{
    return p + (p >> 6);
}

//! Dot products of 4 consecutive trellis rows (row0..row0+3) with NR orthonormally rotated activations held as FP16
//! pairs (trellisPairPad layout; activation j at pairs + j pstride), for the fmt2 tail-biting segments of N bits (N / 32
//! words, no first state, no padding; codebook mul1, or 3INST when kINST). The segment count is fixed at compile time:
//! every lane's tasks are unrolled and all their words are loaded before any decoding; each decoded weight pair is used
//! for all NR activations (per activation the arithmetic of NR = 1). The record scales carry 1 / sqrt(cols) for an
//! unnormalized rotation, hence the sqrt(cols). acc[j][r] is the full (warp-summed) result for every lane.
//! state t is the cyclic 16-bit window at bit tbPos<N>(t). A task decodes half a segment, whose windows start at
//! bit N / 2 h (word N / 64 h; for N = 160 the second half starts inside a word: shifted after loading); the window
//! offsets inside the half are compile-time constants, and the words wrap modulo N / 32.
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
        if constexpr (N % 64 == 0)
        {
            int32_t const base = half_ * (N / 64);
#pragma unroll
            for (int32_t i = 0; i < kHalfWords; ++i)
            {
                int32_t wi = base + i;
                wi = wi >= kWords ? wi - kWords : wi;
                word[k][i] = __ldg(w + wi * 4 * kSegments);
            }
        }
        else
        {
            // N = 160: the second half starts at bit N / 2 = 80, inside a word. Load one more word and shift the
            // half's words down to its first bit (funnel shift by the run-time in-word offset, 0 or 16), so that the
            // window positions below stay compile-time constants.
            int32_t const bitBase = half_ * (N / 2);
            int32_t const base = bitBase >> 5;
            int32_t const sh = bitBase & 31;
            uint32_t raw[kHalfWords + 1];
#pragma unroll
            for (int32_t i = 0; i <= kHalfWords; ++i)
            {
                int32_t wi = base + i;
                wi = wi >= kWords ? wi - kWords : wi;
                raw[i] = __ldg(w + wi * 4 * kSegments);
            }
#pragma unroll
            for (int32_t i = 0; i < kHalfWords; ++i)
                word[k][i] = __funnelshift_r(raw[i], raw[i + 1], sh);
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

//! Dot products of 4 consecutive FP16 rows (row0..row0+3) with NR float activations in shared memory (activation j at
//! activation + j astride); acc[j][r] warp-summed. Each lane covers 8 inputs per step; per activation the arithmetic
//! of NR = 1.
template <int32_t kFormat, int32_t NR = 1>
__device__ __forceinline__ void rowsDot(uint8_t const* values, half const* scales, int32_t row0, int32_t cols,
    float const* activation, int32_t astride, int32_t lane, float (&acc)[NR][4])
{
    constexpr int32_t kElems = 8;
    int64_t const rowBytes = int64_t(cols) * 2;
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
