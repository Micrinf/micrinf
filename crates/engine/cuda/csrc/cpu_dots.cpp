// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// CPU row dots of the Offload strategy's CPU experts (src/cpu_experts.rs): INT8 g128 symmetric (fp16 scales) and
// INT4 g64 asymmetric (fp16 scale + min per group, two values per byte; the activation pre-split into even / odd
// elements and group sums). AVX2 + FMA on x86_64, scalar elsewhere.
#include <cstdint>

#if defined(__x86_64__)
#include <immintrin.h>
#define DOTS_AVX2 __attribute__((target("avx2,fma,f16c")))
namespace
{
DOTS_AVX2 float hsum(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
DOTS_AVX2 float h2f(uint16_t h)
{
    return _cvtsh_ss(h);
}
DOTS_AVX2 float int8_avx2(int8_t const* q, uint16_t const* scales, float const* x, int cols)
{
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < cols / 128; ++g)
    {
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        int8_t const* qg = q + g * 128;
        float const* xg = x + g * 128;
        for (int i = 0; i < 128; i += 16)
        {
            __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const*>(qg + i));
            __m256 const lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            __m256 const hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
            d0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xg + i), d0);
            d1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(xg + i + 8), d1);
        }
        acc = _mm256_fmadd_ps(_mm256_add_ps(d0, d1), _mm256_set1_ps(h2f(scales[g])), acc);
    }
    return hsum(acc);
}
DOTS_AVX2 float int4_avx2(uint8_t const* q, uint16_t const* params, float const* xe, float const* xo, float const* gs, int cols)
{
    __m256i const mask = _mm256_set1_epi32(15);
    float acc = 0.0f;
    for (int g = 0; g < cols / 64; ++g)
    {
        __m256 d = _mm256_setzero_ps();
        int const base = g * 32;
        for (int i = base; i < base + 32; i += 8)
        {
            __m256i const b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<__m128i const*>(q + i)));
            __m256 const lo = _mm256_cvtepi32_ps(_mm256_and_si256(b, mask));
            __m256 const hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(b, 4));
            d = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xe + i), d);
            d = _mm256_fmadd_ps(hi, _mm256_loadu_ps(xo + i), d);
        }
        acc += hsum(d) * h2f(params[2 * g]) + gs[g] * h2f(params[2 * g + 1]);
    }
    return acc;
}
bool const kAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
} // namespace
#endif

extern "C"
{
    // 1 when the AVX2 kernels run (callers use their own scalar code otherwise)
    int micrinf_dots_avx2()
    {
#if defined(__x86_64__)
        return kAvx2 ? 1 : 0;
#else
        return 0;
#endif
    }
    float micrinf_int8_dot(int8_t const* q, uint16_t const* scales, float const* x, int cols)
    {
#if defined(__x86_64__)
        return int8_avx2(q, scales, x, cols);
#else
        (void) q, (void) scales, (void) x, (void) cols;
        return 0.0f;
#endif
    }
    float micrinf_int4_dot(uint8_t const* q, uint16_t const* params, float const* xe, float const* xo, float const* gs, int cols)
    {
#if defined(__x86_64__)
        return int4_avx2(q, params, xe, xo, gs, cols);
#else
        (void) q, (void) params, (void) xe, (void) xo, (void) gs, (void) cols;
        return 0.0f;
#endif
    }
}
