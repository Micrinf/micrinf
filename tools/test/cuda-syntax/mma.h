// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// Stand-in for the header of the CUDA toolkit with the names the kernels use: declarations only, for check-cuda-syntax.sh.
#pragma once
#include <cuda_fp16.h>
namespace nvcuda { namespace wmma {
struct row_major {}; struct col_major {}; struct matrix_a {}; struct matrix_b {}; struct accumulator {};
typedef int layout_t; const layout_t mem_row_major = 0; const layout_t mem_col_major = 1;
template <class Use, int M, int N, int K, class T, class Layout = void> struct fragment { T x[8]; };
template <class F> __device__ void fill_fragment(F&, float);
template <class F, class T> __device__ void load_matrix_sync(F&, const T*, unsigned);
template <class F, class T> __device__ void load_matrix_sync(F&, const T*, unsigned, layout_t);
template <class T, class F> __device__ void store_matrix_sync(T*, const F&, unsigned, layout_t);
template <class D, class A, class B, class C> __device__ void mma_sync(D&, const A&, const B&, const C&);
} }
