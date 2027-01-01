// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Shared helpers of the Muse Glimmer kernels: the sizes they are compiled for (the names of
// crates/engine/common/src/model.rs `muse`, checked against config.json by the engine), bf16 helpers, the INT8 tensor-core
// step, block reductions and the parameter structs. Every kernel takes one parameter struct by value; each struct is
// mirrored by a #[repr(C)] struct in crates/engine/cuda/src/muse/params.rs (pointers first, then 32-bit scalars).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

#define KERNEL extern "C" __global__

typedef __nv_bfloat16 bf16;

constexpr int MUSE_H = 6656, MUSE_FF = 19968, MUSE_NH = 32, MUSE_NKV = 2, MUSE_HD = 128, MUSE_VOCAB = 202048;
// segments (128 columns) of one activation piece (6656 columns): one INT8 step per piece and row
constexpr int PIECE = 52;
constexpr int HDIM = MUSE_HD;
// tree verify: ints per row of the table (depth, then the row of its ancestor at depth 0 .. depth)
constexpr int TREE_W = 17;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <typename O> __device__ __forceinline__ void put(O* p, float v);
template <> __device__ __forceinline__ void put<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void put<bf16>(bf16* p, float v) { *p = __float2bfloat16_rn(v); }

__device__ __forceinline__ void mma_s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// sum over a block of 256 threads (the order every 256-thread norm of the model uses)
__device__ __forceinline__ float block_sum256(float v, float* tmp) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) tmp[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < 8; i++) s += tmp[i];
    __syncthreads();
    return s;
}

// ------------------------------------------------------------------------------------------------ parameter structs
// a product out[row][n] = scale[n] / 32 * sum_piece step[piece][row] * sum(code * x'), INT8 x INT8 (dense.cuh, fm.cuh,
// dense_prefill.cuh): the matrix's words and row scales, the output (bf16 or f32 by kernel), the rotated input rows and
// their steps ([piece][ld]); rows = the valid rows of the pass (the gemv kernels take them from their name)
struct MuseDenseP {
    const uint32_t* w;
    const float* scale;
    void* out;
    const int8_t* xq;
    const float* steps;
    int n, k, ld, rows;
};

// rotations (norms.cuh): x' = blockwise H512 (signs * input) as INT8 codes and one step per piece
struct MuseRotP {
    const bf16* x;        // input (mode 0), the up rows (mode 1), the residual h (mode 2)
    const bf16* g;        // mode 1: the gate rows (silu(g) * x)
    const bf16* a;        // mode 2: the sublayer output added to h after its norm (null: none)
    const float* wpost;   // mode 2: that norm's weight
    bf16* hout;           // mode 2: h + norm(a), when a != null
    const float* w;       // mode 2: the weight of the norm of h
    const int8_t* signs;  // the rotation's signs of the product that reads x'
    int8_t* xq;
    float* steps;
    float* xr;            // the split kernels' scratch: f32 [rows][k]
    unsigned* amax;       // the split kernels' counters: [pieces][ld], zero between passes
    unsigned* cnt;
    int k, ld, mode;
    float peps, eps;
};

struct MuseEmbedP {
    const int* ids;
    const uint32_t* words;  // the embedding's 8-bit trellis rows (host memory mapped into the GPU)
    const float* scale;
    const int8_t* signs;
    bf16* out;
    int k, raw;
    float eps;
};

struct MuseNormP {
    const bf16* x;
    const float* w;
    bf16* out;  // (muse_norm_add: h, updated in place)
    int k;
    float eps;
};

// attention of one layer (attention.cuh). Rows of a pass are consecutive positions *dpos + row, or tree rows (tree != null:
// per row TREE_W ints, [depth, row of its ancestor at depth 0 .. depth]; row i sits in slot *dpos + i at position
// *dpos + depth, its keys are the prefix then its ancestors, the logical keys of a decode step there). block = 1: the rows
// see each other (the draft's block pass).
struct MuseAttnP {
    bf16* q;
    const bf16* k;
    const bf16* v;
    void* kc;
    void* vc;
    __half* ks;
    __half* vs;
    const bf16* gate;
    bf16* out;
    float* part;
    const int* dpos;
    const int* tree;
    int heads, kv_heads, slots, window, int8, block, splits, rows, t0;
    float scale, eps, qscale, theta;
};

struct MuseKvLayer {
    void* k;
    void* v;
    __half* ks;
    __half* vs;
    int slots, int8;
};

// small steps: tree commits, feature rows, the head, counters, the draft (names in the kernels that take them)
struct MuseRowsP {
    const MuseKvLayer* layers;
    const int* moves;
    const int* dpos;
    bf16* x;
    const bf16* src;
    int width, rows, stride, col0;
};

struct MuseHeadP {
    float* logits;
    int* out;
    int* hist;
    const int* step;
    int n, vocab;
    float mult, cap;
};

struct MuseCountP {
    int* p;
    int v;
};

struct MuseConvP {
    const bf16* x;
    const bf16* coef;
    const bf16* base;
    bf16* out;
    int rows, width, group, groups, side, accumulate, coef_stride;
};

struct MuseDraftQkP {
    bf16* q;
    const bf16* k;
    const bf16* v;
    const float* qw;
    const float* kw;
    bf16* kc;
    bf16* vc;
    int heads, kv_heads, slots, pos0;
    float eps, theta;
};

struct MuseTopP {
    const float* x;
    const bf16* w;   // muse_draft_projection: the plain bf16 matrix
    const bf16* xb;  // muse_draft_projection: its input rows
    bf16* outb;
    float* sv;
    int* si;
    float* ov;
    int* oi;
    int n, k, rows, vocab;
};
