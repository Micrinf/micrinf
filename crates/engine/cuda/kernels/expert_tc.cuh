// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Routed experts on the INT8 tensor cores (SM 8.0+; Engine::expert_tc). The trellis records are read as stored (no
// requantization): a weight of the mul1 codebook is w = inv h + bias with h = 1024 + bytesum(s C), s its 16-bit
// state, so a row's dot product with an activation x is
//     sum_t w_t x_t = inv sum_t bytesum(s_t C) x_t + (1024 inv + bias) sum_t x_t.
// The first sum is an integer matrix product: the 4 bytes of s_t C (one IMUL) are 4 consecutive K elements of the
// A operand of mma.m16n8k32 (u8), against x_t repeated 4 times in B (s8). The activation is quantized per vector to
// 16 bits, q = rint(x S) (|q| <= 32639), split into two s8 columns of B (q = 256 hi + lo), so the products are exact
// integers: about the precision of the FP16 path (FP32 instead of FP16 partial sums; the codebook values exact
// instead of rounded to FP16).
//
// The producers (had_in, exp_act) write each vector as 16-bit (lo, hi) byte pairs in the order the tiles read them,
// [half][c][state] / [c][state] words holding the two K slots of lane c (padded rows; the pads hold per-warp partial
// sums of q), plus 1 / S. Each warp computes a 16-row tile: lane (g, c) holds rows g and g + 8; its K slots c and
// c + 4 (A registers a0 / a1 and a2 / a3) are two streams of states, decoded one state per k step:
//   gate_up (16 segments of 128): warp h = half of the row (segments 8h..8h+7); slot c: segment 8h + 2c, slot c + 4:
//     segment 8h + 2c + 1 (adjacent: one 64-bit load reads both words). Block: 2 warps (the halves of 16 rows).
//   down (4 segments): slot c: segment c, states 0..63; slot c + 4: segment c, states 64..127. Block: 4 warps.
// Lanes g = 0 / 1 expand B to the hi / lo column (PRMT); the other columns are zero. The block's rows are one
// contiguous run of the record (rows interleaved in groups of 4): copied to shared memory with cp.async in 4 stages
// (word ranges), each consumed as it lands.
#pragma once
#include <utility>
#include "common.cuh"
#include "trellis.cuh"

namespace etc
{
constexpr uint32_t kMUL = 0x83dcd12du;
constexpr int kQMAX = 32639;     // q = 256 hi + lo with hi, lo in s8
constexpr int kDN_ROW = 68;      // words per segment of B: states (j, 64 + j) for j < 64, then 4 pads
constexpr int kGU_BWORDS = 16 * kDN_ROW; // per token (gate_up input: 16 segments)
constexpr int kDN_BWORDS = 4 * kDN_ROW;  // per routed pair (down input: 4 segments)
constexpr int kSTAGES = 4;

//! Words of one segment of a K-bit trellis row (the 4-bit format: 17).
template <int K>
__host__ __device__ constexpr int words()
{
    return K == 4 ? 17 : (127 * K + 16 + 31) / 32;
}
//! States per period (a whole number of words).
template <int K>
__host__ __device__ constexpr int period()
{
    return K == 4 ? 8 : (K == 3 ? 32 : 16);
}

__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

//! The 16-bit state at bit OFF of the 64-bit window (hi:lo).
template <int OFF>
__device__ __forceinline__ uint32_t win(uint32_t lo, uint32_t hi)
{
    if constexpr (OFF == 0)
        return __byte_perm(lo, 0u, 0x4410);
    else if constexpr (OFF == 8)
        return __byte_perm(lo, 0u, 0x4421);
    else if constexpr (OFF == 16)
        return lo >> 16;
    else if constexpr (OFF < 16)
        return (lo >> OFF) & 0xffffu;
    else
        return __funnelshift_r(lo, hi, OFF) & 0xffffu;
}

__device__ __forceinline__ void cp16(void* smem, const void* gmem)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

//! 16-bit (lo, hi) byte pair of q = 256 hi + lo with hi, lo in s8.
__device__ __forceinline__ uint16_t split(int q)
{
    const int l = static_cast<int8_t>(q & 0xff);
    const int h = (q - l) >> 8;
    return static_cast<uint16_t>((static_cast<uint32_t>(h) & 0xffu) << 8 | (static_cast<uint32_t>(l) & 0xffu));
}

//! Block-wide max of v (>= 0; red: 33 floats of shared memory).
__device__ __forceinline__ float block_max(float v, float* red)
{
    v = warp_max(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0)
        red[warp] = v;
    __syncthreads();
    float m = 0.0f;
    for (int w = 0; w < int(blockDim.x >> 5); ++w)
        m = fmaxf(m, red[w]);
    return m;
}
__device__ __forceinline__ int warp_isum(int v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

//! Final value of a row: (inv D + (1024 inv + bias) sum q) / S times the record's row scale and sqrt(cols).
__device__ __forceinline__ float finish(float d, float invS, float sq, float rowScale, float norm)
{
    const float inv = __half2float(__ushort_as_half(0x1eee));
    const float c1 = 1024.0f * inv + __half2float(__ushort_as_half(0xc931));
    return fmaf(inv, d, c1 * sq) * invS * rowScale * norm;
}

//! One k step of state J of a period: the A registers of the 4 streams (rows g, g + 8 x slots), B expanded from the
//! packed (lo, hi) pairs, the mma into one of two accumulators (alternating: two independent chains).
template <int K, int J, int NW>
__device__ __forceinline__ void step(int (&acc)[2][4], const uint32_t (&wa)[2][NW], const uint32_t (&wb)[2][NW],
    const uint32_t (&bw)[period<K>()], uint32_t selA, uint32_t selB)
{
    constexpr int kBit = K * J;
    constexpr int kW = kBit / 32;
    constexpr int kOff = kBit % 32;
    const uint32_t a0 = win<kOff>(wa[0][kW], wa[0][kW + 1]) * kMUL;
    const uint32_t a1 = win<kOff>(wa[1][kW], wa[1][kW + 1]) * kMUL;
    const uint32_t a2 = win<kOff>(wb[0][kW], wb[0][kW + 1]) * kMUL;
    const uint32_t a3 = win<kOff>(wb[1][kW], wb[1][kW + 1]) * kMUL;
    mma(acc[J & 1], a0, a1, a2, a3, __byte_perm(bw[J], 0u, selA), __byte_perm(bw[J], 0u, selB));
}
template <int K, int NW, int... J>
__device__ __forceinline__ void period_steps(int (&acc)[2][4], const uint32_t (&wa)[2][NW], const uint32_t (&wb)[2][NW],
    const uint32_t (&bw)[period<K>()], uint32_t selA, uint32_t selB, std::integer_sequence<int, J...>)
{
    (step<K, J, NW>(acc, wa, wb, bw, selA, selB), ...);
}

//! B selectors of lane g: hi column (g = 0), lo column (g = 1), zero (g >= 2: byte 4 = the zero operand).
__device__ __forceinline__ void selectors(int g, uint32_t& selA, uint32_t& selB)
{
    selA = g == 0 ? 0x1111u : (g == 1 ? 0x0000u : 0x4444u);
    selB = g == 0 ? 0x3333u : (g == 1 ? 0x2222u : 0x4444u);
}

} // namespace etc
