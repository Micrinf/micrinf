// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace micrinf
{
namespace trellis_cpu
{

//! CPU GEMVs over trellis expert records (record formats 2 / 3: rows4 layout, mul1 codebook). The approach follows ExLlamaV3's CPU MoE kernel for mul1 (exllamav3_ext/cpu/moe_mul1.cpp, MIT License,
//! Copyright (c) 2025 Turboderp): the mul1 value of a state s is affine in the byte sum of s * 0x83DCD12D, so with
//! int8 activations x8 (one scale q per row) a dot product is
//!   sum_k w_k x_k = q * (kInv * sum_k bytesum_k * x8_k + c0 * sum_k x8_k),
//! and on AVX2 the byte sums come from vpmaddubsw (pair sums <= 510) followed by one vpmaddwd per activation row.
//! Rows whose int8 quantization would zero too many values are carried as two int8 rows (high and low part), also as
//! in ExLlamaV3. The kernels are this repository's own, written for its record layout: rows interleaved in groups of
//! four, 128-weight segments, state t = bits K t .. K t + 15 of a segment's stream. Inputs are 2048 (gate-up) or 512
//! (down) wide.

constexpr int32_t kSEGMENT = 128;
constexpr int32_t kMAX_SLOTS = 8;              //!< activation rows of one GEMV call: up to 4 tokens, 1 or 2 rows each
constexpr int32_t kSLOT_WORDS = kSEGMENT * 8; //!< int32 words of one prepared activation row
//! gemv `bits` of an fmt2 part with the 3INST codebook (records 192..255 at rate codes up to the store's highest):
//! kINST + segment bits; the constants per rate code in gInst3 (micrinf_trellis_set_inst3)
constexpr int32_t kINST = 0x1000;

//! One prepared activation row: kSLOT_WORDS int32 words holding, per state, the 16 segments' int8 values as int16
//! (2048-wide rows) or the 4 segments' values twice as (x, x) int16 pairs (512-wide rows); 32-byte aligned.
struct Slot
{
    int32_t const* xd;
    float q;     //!< quantization step
    int32_t sum; //!< sum of the int8 values
    int32_t row; //!< output row (token) the slot adds into
};

struct Prepared
{
    int32_t slots{};
    Slot slot[kMAX_SLOTS]{};
};

//! The store's 3INST constants per rate code (MULT, ADD, MASK, XOR).
extern uint32_t gInst3[8][4];

//! True when the CPU has AVX2, FMA and F16C (the only implementation).
bool supported();

//! Quantize one rotated activation row (cols 2048 or 512) into one or two slots whose words go to @p storage
//! (2 * kSLOT_WORDS int32, 32-byte aligned). Returns the number of slots written to @p out.
int32_t prepareRow(float const* x, int32_t cols, int32_t outRow, int32_t* storage, Slot* out);

//! out[slot.row * outStride + r] += dot product of row r of one projection with each slot, for rows [rowBegin,
//! rowEnd) (multiples of 4). values / scales are the projection's parts of a record (scales FP32, including
//! 1 / sqrt(cols)); bits is 2, 3, 4 or 6 (step bits), 192..768 (an fmt2 tail-biting segment of that many bits,
//! mul1), or kINST + 192..768 (the 3INST codebook, gInst3's constants of that rate code).
void gemv(uint32_t const* values, float const* scales, int32_t bits, int32_t cols, Prepared const& prepared,
    int32_t rowBegin, int32_t rowEnd, float* out, int32_t outStride);

//! v = H diag(sign) v / sqrt(n) in place (n a power of two, Sylvester order).
void rotate(float* v, int8_t const* sign, int32_t n);

} // namespace trellis_cpu
} // namespace micrinf
