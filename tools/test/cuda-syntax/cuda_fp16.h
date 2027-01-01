// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// Stand-in for the header of the CUDA toolkit with the names the kernels use: declarations only, for check-cuda-syntax.sh.
#pragma once
#include <stdint.h>
#include <stddef.h>
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__ __restrict
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
struct __uint3 { unsigned x, y, z; };
struct __dim3 { unsigned x, y, z; };
extern __device__ const __uint3 threadIdx; extern __device__ const __uint3 blockIdx;
extern __device__ const __dim3 blockDim; extern __device__ const __dim3 gridDim;
extern __device__ const int warpSize;
struct __half { unsigned short x; __device__ __half() {} __device__ __half(float); __device__ __half(int); __device__ operator float() const; };
struct __half2 { __half x, y; __device__ __half2() {} __device__ __half2(__half a, __half b) : x(a), y(b) {} };
typedef __half half; typedef __half2 half2;
struct float2 { float x, y; }; struct float4 { float x, y, z, w; };
struct int2 { int x, y; }; struct int4 { int x, y, z, w; };
struct uint2 { unsigned x, y; }; struct uint4 { unsigned x, y, z, w; };
struct longlong2 { long long x, y; }; struct ulonglong2 { unsigned long long x, y; };
struct short2 { short x, y; }; struct ushort2 { unsigned short x, y; };
__device__ float2 make_float2(float, float); __device__ float4 make_float4(float, float, float, float);
__device__ int2 make_int2(int, int); __device__ int4 make_int4(int, int, int, int);
__device__ uint2 make_uint2(unsigned, unsigned); __device__ uint4 make_uint4(unsigned, unsigned, unsigned, unsigned);
__device__ float __half2float(__half); __device__ __half __float2half(float); __device__ __half __float2half_rn(float);
__device__ float2 __half22float2(__half2); __device__ __half2 __floats2half2_rn(float, float); __device__ __half2 __float22half2_rn(float2);
__device__ __half2 __float2half2_rn(float); __device__ __half2 __half2half2(__half); __device__ __half2 __halves2half2(__half, __half);
__device__ __half __low2half(__half2); __device__ __half __high2half(__half2);
__device__ __half __hmul(__half, __half); __device__ __half __hadd(__half, __half); __device__ __half __hsub(__half, __half); __device__ __half __hdiv(__half, __half);
__device__ __half __hfma(__half, __half, __half);
__device__ __half2 __hmul2(__half2, __half2); __device__ __half2 __hadd2(__half2, __half2); __device__ __half2 __hfma2(__half2, __half2, __half2);
__device__ __half __ushort_as_half(unsigned short); __device__ unsigned short __half_as_ushort(__half);
__device__ float __uint_as_float(unsigned); __device__ unsigned __float_as_uint(float); __device__ int __float_as_int(float); __device__ float __int_as_float(int);
__device__ float __expf(float); __device__ float __logf(float); __device__ float __fdividef(float, float); __device__ float __sinf(float); __device__ float __cosf(float);
__device__ float __frcp_rn(float); __device__ float __fsqrt_rn(float); __device__ float __fmaf_rn(float, float, float);
__device__ float rsqrtf(float); __device__ float expf(float); __device__ float logf(float); __device__ float sqrtf(float); __device__ float fabsf(float);
__device__ float fmaxf(float, float); __device__ float fminf(float, float); __device__ float tanhf(float); __device__ float erff(float); __device__ float log1pf(float);
__device__ float floorf(float); __device__ float ceilf(float); __device__ float powf(float, float); __device__ float rintf(float); __device__ float truncf(float);
__device__ float exp2f(float); __device__ float __powf(float, float); __device__ float fmaf(float, float, float); __device__ float copysignf(float, float);
__device__ float sinf(float); __device__ float cosf(float); __device__ float sigmoidf(float);
__device__ int abs(int); __device__ int min(int, int); __device__ int max(int, int);
__device__ unsigned min(unsigned, unsigned); __device__ unsigned max(unsigned, unsigned);
__device__ long long min(long long, long long); __device__ long long max(long long, long long);
__device__ size_t min(size_t, size_t); __device__ size_t max(size_t, size_t);
__device__ void __syncthreads(); __device__ void __syncwarp(unsigned = 0xffffffffu); __device__ void __threadfence(); __device__ void __threadfence_system(); __device__ void __threadfence_block();
__device__ void __nanosleep(unsigned);
template <class T> __device__ T __shfl_xor_sync(unsigned, T, int, int = 32);
template <class T> __device__ T __shfl_sync(unsigned, T, int, int = 32);
template <class T> __device__ T __shfl_up_sync(unsigned, T, unsigned, int = 32);
template <class T> __device__ T __shfl_down_sync(unsigned, T, unsigned, int = 32);
__device__ unsigned __ballot_sync(unsigned, int); __device__ int __any_sync(unsigned, int); __device__ int __all_sync(unsigned, int);
__device__ unsigned __activemask(); __device__ unsigned __match_any_sync(unsigned, unsigned);
template <class T> __device__ T __ldg(const T*); template <class T> __device__ T __ldcg(const T*); template <class T> __device__ T __ldcv(const T*);
template <class T> __device__ T __ldca(const T*); template <class T> __device__ T __ldcs(const T*); template <class T> __device__ T __ldlu(const T*);
template <class T> __device__ void __stcg(T*, T); template <class T> __device__ void __stcs(T*, T); template <class T> __device__ void __stwt(T*, T);
__device__ unsigned __funnelshift_r(unsigned, unsigned, unsigned); __device__ unsigned __funnelshift_l(unsigned, unsigned, unsigned);
__device__ unsigned __byte_perm(unsigned, unsigned, unsigned); __device__ int __popc(unsigned); __device__ int __popcll(unsigned long long);
__device__ int __ffs(int); __device__ int __ffsll(long long); __device__ int __clz(int); __device__ int __clzll(long long); __device__ unsigned __brev(unsigned);
__device__ int __dp4a(int, int, int); __device__ unsigned __dp4a(unsigned, unsigned, unsigned);
__device__ int __mul24(int, int); __device__ unsigned __umulhi(unsigned, unsigned); __device__ unsigned long long __umul64hi(unsigned long long, unsigned long long);
__device__ int atomicAdd(int*, int); __device__ unsigned atomicAdd(unsigned*, unsigned); __device__ float atomicAdd(float*, float);
__device__ unsigned long long atomicAdd(unsigned long long*, unsigned long long);
__device__ int atomicMax(int*, int); __device__ unsigned atomicMax(unsigned*, unsigned); __device__ int atomicMin(int*, int); __device__ unsigned atomicMin(unsigned*, unsigned);
__device__ unsigned atomicOr(unsigned*, unsigned); __device__ int atomicOr(int*, int); __device__ unsigned atomicAnd(unsigned*, unsigned);
__device__ unsigned atomicExch(unsigned*, unsigned); __device__ int atomicExch(int*, int);
__device__ unsigned atomicCAS(unsigned*, unsigned, unsigned); __device__ int atomicCAS(int*, int, int); __device__ unsigned long long atomicCAS(unsigned long long*, unsigned long long, unsigned long long);
__device__ unsigned atomicInc(unsigned*, unsigned);
#include <math.h>
struct char4 { signed char x, y, z, w; }; struct uchar4 { unsigned char x, y, z, w; };
__device__ char4 make_char4(signed char, signed char, signed char, signed char);
__device__ void sincosf(float, float*, float*);
struct char2 { signed char x, y; };
__device__ float __fdiv_rn(float, float); __device__ float __fmul_rn(float, float); __device__ float __fadd_rn(float, float); __device__ float __fsub_rn(float, float);
__device__ size_t __cvta_generic_to_shared(const void*);
