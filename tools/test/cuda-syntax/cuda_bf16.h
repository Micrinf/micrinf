// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// Stand-in for the header of the CUDA toolkit with the names the kernels use: declarations only, for check-cuda-syntax.sh.
#pragma once
#include <cuda_fp16.h>
struct __nv_bfloat16 { unsigned short x; __device__ __nv_bfloat16() {} __device__ __nv_bfloat16(float); __device__ operator float() const; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
__device__ __nv_bfloat16 __float2bfloat16_rn(float); __device__ __nv_bfloat16 __float2bfloat16(float); __device__ float __bfloat162float(__nv_bfloat16);
__device__ float __low2float(__nv_bfloat162); __device__ float __high2float(__nv_bfloat162);
