// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Chunked prefill, DeltaNet layers (see dense_prefill.cuh).
#pragma once

// ------------------------------------------------------------------------------------------------- DeltaNet
// conv1d (K 4) + silu over the sequence for the CD = 8192 q / k / v channels; taps before row 0 come from the conv
// state (3 rows). cv[r][c] = fp16(co * fp16(sigmoid(co))). grid (CD / 256, S)
struct PfDeltaConvP
{
    const half* qkvz; // [S][12288]
    const half* cst;  // [3][CD]
    const half* cw;
    half* cv;         // [S][CD]
};
KERNEL void __launch_bounds__(256) pf_delta_conv(PfDeltaConvP p)
{
    PDL_START();
    constexpr int CD = 8192, W = 12288;
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        int t = r - 3 + j;
        half x = t < 0 ? p.cst[(3 + t) * CD + c] : p.qkvz[(size_t)t * W + c];
        acc = acc + __half2float(p.cw[c * 4 + j]) * __half2float(x);
    }
    // same expression as delta_step: one float sum of the 4 products
    half co = __float2half(acc);
    half sgm = __float2half(1.0f / (1.0f + expf(-__half2float(co))));
    p.cv[(size_t)r * CD + c] = __hmul(co, sgm);
}

// new conv state = the last 3 inputs (rows S - 3 .. S - 1, older ones from the old state when S < 3); in place safe
struct PfConvStateP
{
    const half* qkvz;
    const half* cst;
    half* nst;
    int S;
};
KERNEL void __launch_bounds__(256) pf_conv_state(PfConvStateP p)
{
    PDL_START();
    constexpr int CD = 8192, W = 12288;
    const int c = blockIdx.x * 256 + threadIdx.x;
    half v[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        int t = p.S - 3 + i;
        v[i] = t < 0 ? p.cst[(3 + t) * CD + c] : p.qkvz[(size_t)t * W + c];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
        p.nst[i * CD + c] = v[i];
}

// q / k l2norm (rms_norm with eps / DK, then the fp16 readout scales of delta_step), beta and g, per row:
// grid (S), 32 warps: warps 0..15 q of key head w, 16..31 k of key head w - 16; then lanes compute beta / g
struct PfDeltaQkP
{
    const half* cv;
    const half* ba; // [S][64]
    const half* alog;
    const half* dtb;
    float* q;   // [S][16][128]
    float* k;   // [S][16][128]
    float* bg;  // [S][2][32]: beta, g
    float eps;
};
KERNEL void __launch_bounds__(1024) pf_delta_qk(PfDeltaQkP p)
{
    PDL_START();
    constexpr int DK = 128, CD = 8192, KD = 2048;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isq = warp < 16;
    const int hk = warp & 15;
    const half* src = p.cv + (size_t)r * CD + (isq ? 0 : KD) + hk * DK;
    float v[4], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        v[j] = __half2float(src[lane * 4 + j]);
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    float rr = rsqrtf(ss / float(DK) + p.eps / float(DK));
    float inv = rsqrtf(float(DK));
    half scl = __float2half(isq ? inv * inv : inv);
    float* dst = (isq ? p.q : p.k) + ((size_t)r * 16 + hk) * DK + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j] = __half2float(__hmul(__float2half(v[j] * rr), scl));
    if (warp == 0)
    {
        int h = lane;
        float b = __half2float(p.ba[r * 64 + h]), a = __half2float(p.ba[r * 64 + 32 + h]);
        p.bg[r * 64 + h] = __half2float(__float2half(1.0f / (1.0f + expf(-b))));
        float xa = a + __half2float(p.dtb[h]);
        float sp = fmaxf(xa, 0.0f) + log1pf(expf(-fabsf(xa)));
        p.bg[r * 64 + 32 + h] = expf(-expf(__half2float(p.alog[h])) * sp);
    }
}

// sequential gated delta rule over the S rows: block (value head h, quarter qr) keeps rows qr*32 .. +32 of the head's
// f32 state in registers (warp: 4 rows, lane: 4 of 128 k); o[r][h 128 + row] = fp16-rounded head output.
struct PfDeltaScanP
{
    const float* q;
    const float* k;
    const half* cv;
    const float* bg;
    float* st;
    float* o; // [S][4096]
    int S;
};
// thread layout: block (value head h, half hh) of 256 threads = 64 state rows x 4 quarters of 32 k; each thread keeps
// its 32 state values in registers. The k / q / v / beta / g of 32 tokens are staged in shared memory per tile (one
// barrier per 32 tokens; quarters padded to 36 floats against bank conflicts); 2 shuffles per reduction.
constexpr int DS_T = 32;
constexpr int DS_Q = 36;
template <int RB>
__device__ __forceinline__ void pf_delta_scan_t(const PfDeltaScanP& p)
{
    constexpr int NTH = 4 * RB, NB = 128 / RB;
    constexpr int DK = 128, DV = 128;
    __shared__ __align__(16) float ks[DS_T][4 * DS_Q];
    __shared__ __align__(16) float qs[DS_T][4 * DS_Q];
    __shared__ float vs[DS_T][RB];
    __shared__ float bs[DS_T][2];
    const int h = blockIdx.x / NB, hk = h >> 1, half_ = blockIdx.x % NB;
    const int tid = threadIdx.x;
    const int rl = tid >> 2, row = half_ * RB + rl, qd = tid & 3;
    float s[32];
    const float* sp = p.st + ((size_t)h * DV + row) * DK + qd * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4)
    {
        float4 v = *reinterpret_cast<const float4*>(sp + i);
        s[i] = v.x;
        s[i + 1] = v.y;
        s[i + 2] = v.z;
        s[i + 3] = v.w;
    }
    for (int t0 = 0; t0 < p.S; t0 += DS_T)
    {
        const int tn = min(DS_T, p.S - t0);
        __syncthreads();
        for (int e = tid; e < tn * 32; e += NTH)
        {
            int t = e >> 5, c4 = (e & 31) * 4; // float4 c4 .. c4 + 3 of k and q
            float4 kv4 = *reinterpret_cast<const float4*>(p.k + ((size_t)(t0 + t) * 16 + hk) * DK + c4);
            float4 qv4 = *reinterpret_cast<const float4*>(p.q + ((size_t)(t0 + t) * 16 + hk) * DK + c4);
            int o = (c4 >> 5) * DS_Q + (c4 & 31);
            *reinterpret_cast<float4*>(&ks[t][o]) = kv4;
            *reinterpret_cast<float4*>(&qs[t][o]) = qv4;
        }
        for (int e = tid; e < tn * RB; e += NTH)
        {
            int t = e / RB, r = e % RB;
            vs[t][r] = __half2float(p.cv[(size_t)(t0 + t) * 8192 + 4096 + h * DV + half_ * RB + r]);
        }
        if (tid < tn * 2)
            bs[tid >> 1][tid & 1] = p.bg[(t0 + (tid >> 1)) * 64 + (tid & 1) * 32 + h];
        __syncthreads();
        for (int t = 0; t < tn; ++t)
        {
            const float beta = bs[t][0], g = bs[t][1];
            const float* kp = &ks[t][qd * DS_Q];
            const float* qp = &qs[t][qd * DS_Q];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i += 4)
            {
                float4 k4 = *reinterpret_cast<const float4*>(kp + i);
                s[i] *= g;
                s[i + 1] *= g;
                s[i + 2] *= g;
                s[i + 3] *= g;
                a0 = fmaf(s[i], k4.x, a0);
                a1 = fmaf(s[i + 1], k4.y, a1);
                a2 = fmaf(s[i + 2], k4.z, a2);
                a3 = fmaf(s[i + 3], k4.w, a3);
            }
            float kv = (a0 + a1) + (a2 + a3);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            const float delta = (vs[t][rl] - kv) * beta;
            a0 = a1 = a2 = a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i += 4)
            {
                float4 k4 = *reinterpret_cast<const float4*>(kp + i);
                float4 q4 = *reinterpret_cast<const float4*>(qp + i);
                s[i] = fmaf(k4.x, delta, s[i]);
                s[i + 1] = fmaf(k4.y, delta, s[i + 1]);
                s[i + 2] = fmaf(k4.z, delta, s[i + 2]);
                s[i + 3] = fmaf(k4.w, delta, s[i + 3]);
                a0 = fmaf(s[i], q4.x, a0);
                a1 = fmaf(s[i + 1], q4.y, a1);
                a2 = fmaf(s[i + 2], q4.z, a2);
                a3 = fmaf(s[i + 3], q4.w, a3);
            }
            float out = (a0 + a1) + (a2 + a3);
            out += __shfl_xor_sync(0xffffffffu, out, 1);
            out += __shfl_xor_sync(0xffffffffu, out, 2);
            if (qd == 0)
                p.o[(size_t)(t0 + t) * 4096 + h * DV + row] = __half2float(__float2half(out));
        }
    }
    float* dp = p.st + ((size_t)h * DV + row) * DK + qd * 32;
#pragma unroll
    for (int i = 0; i < 32; i += 4)
        *reinterpret_cast<float4*>(dp + i) = make_float4(s[i], s[i + 1], s[i + 2], s[i + 3]);
}

KERNEL void __launch_bounds__(256) pf_delta_scan(PfDeltaScanP p)
{
    PDL_START();
    pf_delta_scan_t<64>(p);
}
KERNEL void __launch_bounds__(128) pf_delta_scan32(PfDeltaScanP p)
{
    PDL_START();
    pf_delta_scan_t<32>(p);
}
KERNEL void __launch_bounds__(64) pf_delta_scan16(PfDeltaScanP p)
{
    PDL_START();
    pf_delta_scan_t<16>(p);
}

// RMSNormGated of the head outputs (as qmv8 M_DOUT's staging): xg[r][i] fp16. grid (S), 256 threads (8 warps, 4 heads each)
struct PfGatedNormP
{
    const float* o;
    const half* qkvz;
    const half* nw;
    half* xg;
    float eps;
};
KERNEL void __launch_bounds__(256) pf_gated_norm(PfGatedNormP p)
{
    PDL_START();
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int h = warp; h < 32; h += 8)
    {
        float v[4], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            v[j] = p.o[(size_t)r * 4096 + h * 128 + lane * 4 + j];
            ss += v[j] * v[j];
        }
        ss = warp_sum(ss);
        float rinv = rsqrtf(ss / 128.0f + p.eps);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int i = h * 128 + lane * 4 + j;
            half hn = __hmul(p.nw[i & 127], __float2half(v[j] * rinv));
            float z = __half2float(p.qkvz[(size_t)r * 12288 + 8192 + i]);
            p.xg[(size_t)r * 4096 + i] = __float2half(__half2float(hn) * sigf(z));
        }
    }
}
