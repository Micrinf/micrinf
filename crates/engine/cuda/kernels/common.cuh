// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Shared helpers of the CUDA kernels. Element-wise functions follow the fp16 op sequence of the Metal engine's
// kernels (src/kernels/engine_header.metal), which are ported from Apple MLX; see NOTICE for the MLX license.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#define KERNEL extern "C" __global__

// Programmatic dependent launch (SM 9.0+): kernels may be launched before the previous kernel in the stream has
// finished (the host sets the launch attribute); every kernel waits here before touching anything the previous
// kernels write. No-op on older architectures and for launches without the attribute.
// PDL_START: wait for the previous kernel. (Triggering the next launch early, griddepcontrol.launch_dependents right
// after the wait, was measured slower on Thor: the waiting blocks of the next kernel take SM slots.)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT()
#define PDL_TRIGGER()
#endif
#define PDL_START()                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        PDL_WAIT();                                                                                                    \
    } while (0)

typedef half f16;

__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// MLX Sigmoid on fp16: y = 1 / (1 + exp(|x|)), x < 0 ? y : 1 - y (computed in float, rounded once)
__device__ __forceinline__ half hsig(half x)
{
    float xf = __half2float(x);
    float y = 1.0f / (1.0f + expf(fabsf(xf)));
    return __float2half(xf < 0.0f ? y : 1.0f - y);
}
// silu as the reference writes it: x * sigmoid(x), fp16 ops
__device__ __forceinline__ half hsilu(half x)
{
    return __hmul(x, hsig(x));
}
__device__ __forceinline__ float sigf(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// Block-wide sum of one float per thread (blockDim.x a multiple of 32, <= 1024); result valid for every thread.
__device__ __forceinline__ float block_sum(float v, float* red)
{
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0)
        red[w] = v;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}

// u8 -> float exactly via the mantissa of 2^23 (no I2F)
__device__ __forceinline__ float u8f(uint32_t word, int b)
{
    return __uint_as_float(__byte_perm(word, 0x4B000000u, 0x7440 + b)) - 8388608.0f;
}

// ------------------------------------------------------------------ INT8 KV cache rows (KQ = group size, 0 = fp16)
// row = HD int8 values then HD / KQ fp16 scales; s = fp16(absmax / 127), q = clamp(rint(x / s)), value fp16(q * s)
template <int HD, int KQ>
__host__ __device__ constexpr int kv_row_bytes()
{
    return KQ == 0 ? 2 * HD : HD + 2 * (HD / KQ);
}
