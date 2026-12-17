// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Chunked prefill: S rows (positions p0 .. p0 + S - 1) per kernel. The dense projections run as cuBLAS FP16 GEMMs on
// cached FP16 weights (host side); these kernels are the per-row glue, the sequential Gated DeltaNet scan, causal /
// QSA attention and the grouped routed-expert GEMM. Every kernel leaves the decode state (KV, indexer keys, DeltaNet
// state, conv / PLE states) exactly where S decode steps would. Included by kernels.cu.
// This file: the per-row glue of the dense layers (weight dequantization, residual bus, PLE); the others of the prefill:
// deltanet_prefill.cuh, attention_prefill.cuh, experts_prefill.cuh.
#pragma once


constexpr int PF_H = 2048;
constexpr int PF_HC = 8192;

// ------------------------------------------------------------------------------------------------- weights
// INT8 affine g128 (u8 [N][K], s / b fp16 [N][K / 128]) -> fp16 [N][K] (the prefill weight cache)
struct Deq8P
{
    const uint8_t* w;
    const half* s;
    const half* b;
    half* out;
    long long n; // N * K
    int K;
};
KERNEL void __launch_bounds__(256) deq8_f16(Deq8P p)
{
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= p.n)
        return;
    long long g = i / 128;
    float s = __half2float(p.s[g]), b = __half2float(p.b[g]);
    uint2 q = *reinterpret_cast<const uint2*>(p.w + i);
    half o[8];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        o[j] = __float2half(s * u8f(q.x, j) + b);
        o[4 + j] = __float2half(s * u8f(q.y, j) + b);
    }
    *reinterpret_cast<uint4*>(p.out + i) = *reinterpret_cast<uint4*>(o);
}

// ------------------------------------------------------------------------------------------------- residual bus
struct PfEmbedP
{
    const half* rows; // [S][H]
    half* hx;         // [S][4 H]
};
KERNEL void __launch_bounds__(256) pf_embed(PfEmbedP p)
{
    PDL_START();
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    half v = p.rows[(size_t)r * PF_H + i];
#pragma unroll
    for (int s = 0; s < 4; ++s)
        p.hx[(size_t)r * PF_HC + s * PF_H + i] = v;
}

// hyper_norm per row: grid (4, S)
KERNEL void __launch_bounds__(256) pf_hyper_norm(HnP p)
{
    PDL_START();
    const int r = blockIdx.y;
    HnP q = p;
    q.hx = p.hx + (size_t)r * PF_HC;
    q.hn = p.hn + (size_t)r * PF_HC;
    q.bip = p.bip + r * 16;
    constexpr int H = PF_H;
    __shared__ float red[33];
    const int s = blockIdx.x, tid = threadIdx.x;
    const half* x = q.hx + s * H;
    float v[8], a = 0.0f;
    // 16-byte loads and stores (8 halves per thread)
    uint4 xv = *reinterpret_cast<const uint4*>(x + tid * 8);
    uint4 nv = *reinterpret_cast<const uint4*>(q.nw + s * H + tid * 8);
    const half* xh = reinterpret_cast<const half*>(&xv);
    const half* nh = reinterpret_cast<const half*>(&nv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        v[j] = __half2float(xh[j]);
        a += v[j] * v[j];
    }
    a = block_sum(a, red);
    const float inv = rsqrtf(a / H + q.eps);
    float hn[8];
    uint4 ov;
    half* oh = reinterpret_cast<half*>(&ov);
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        half h = __float2half(v[j] * inv * (1.0f + __half2float(nh[j])));
        oh[j] = h;
        hn[j] = __half2float(h);
    }
    *reinterpret_cast<uint4*>(q.hn + s * H + tid * 8) = ov;
    if (q.bw == nullptr)
        return;
    for (int rr = 0; rr < 4; ++rr)
    {
        float d = 0.0f;
        uint4 bv = __ldg(reinterpret_cast<const uint4*>(q.bw + (size_t)rr * 4 * H + s * H + tid * 8));
        const half* bh = reinterpret_cast<const half*>(&bv);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            d += __half2float(bh[j]) * hn[j];
        d = block_sum(d, red);
        if (tid == 0)
            q.bip[rr * 4 + s] = d;
    }
}

// elementwise: out[i] = silu(x[i] / 4) (hyper-connection down -> up input); or SwiGLU of [S][2 I] rows
struct PfEltP
{
    const half* x;
    half* out;
    long long n;
    int I; // SwiGLU: intermediate width (row of x = 2 I values); 0: silu(x / 4)
};
KERNEL void __launch_bounds__(256) pf_elt(PfEltP p)
{
    PDL_START();
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n)
        return;
    if (p.I == 0)
        p.out[i] = hsilu(__hdiv(p.x[i], __float2half(4.0f)));
    else
    {
        long long r = i / p.I, c = i % p.I;
        p.out[i] = __hmul(hsilu(p.x[r * 2 * p.I + c]), p.x[r * 2 * p.I + p.I + c]);
    }
}

// mixed[r][c] = mean_s sigmoid(up[r][s H + c]) hn[r][s H + c] (fp16 ops as qmv8_hup); inj[r][j] = 2 sigmoid(bi / 4)
struct PfMixP
{
    const half* up;
    const half* hn;
    const float* bip; // [S][16] or null
    half* mixed;      // [S][H]
    half* inj;        // [S][4]
};
KERNEL void __launch_bounds__(256) pf_hyper_mix(PfMixP p)
{
    PDL_START();
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    half m = __float2half(0.0f);
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        size_t o = (size_t)r * PF_HC + s * PF_H + c;
        half pr = __hmul(hsig(p.up[o]), p.hn[o]);
        m = __hadd(pr, m);
    }
    p.mixed[(size_t)r * PF_H + c] = __hmul(m, __float2half(0.25f));
    if (p.bip != nullptr && blockIdx.x == 0 && threadIdx.x < 4)
    {
        const float* b = p.bip + r * 16 + threadIdx.x * 4;
        half t = __hdiv(__float2half(b[0] + b[1] + b[2] + b[3]), __float2half(4.0f));
        p.inj[r * 4 + threadIdx.x] = __hmul(__float2half(2.0f), hsig(t));
    }
}

// hx[r][s H + c] += fp16(y[r][c] inj[r][s])
struct PfInjectP
{
    const half* y;
    const half* inj;
    half* hx;
};
KERNEL void __launch_bounds__(256) pf_inject(PfInjectP p)
{
    PDL_START();
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    half yv = p.y[(size_t)r * PF_H + c];
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        size_t o = (size_t)r * PF_HC + s * PF_H + c;
        p.hx[o] = __hadd(p.hx[o], __hmul(yv, p.inj[r * 4 + s]));
    }
}

// ------------------------------------------------------------------------------------------------- PLE
// gate per (stream, row): grid (4, S)
struct PfPleGateP
{
    const half* kn;
    const half* qn;
    const half* val;
    half* gv;
    float sq;
};
KERNEL void __launch_bounds__(512) pf_ple_gate(PfPleGateP p)
{
    PDL_START();
    __shared__ float red[33];
    __shared__ float gsh;
    const int s = blockIdx.x, r = blockIdx.y, H = PF_H;
    const half* kn = p.kn + (size_t)r * PF_HC;
    const half* qn = p.qn + (size_t)r * PF_HC;
    float t = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        t += __half2float(kn[s * H + i]) * __half2float(qn[s * H + i]);
    t = block_sum(t, red);
    if (threadIdx.x == 0)
    {
        float g = t / p.sq;
        float m = fmaxf(fabsf(g), 1e-6f);
        g = sqrtf(m) * (float)((g > 0.0f) - (g < 0.0f));
        float y = 1.0f / (1.0f + expf(fabsf(g)));
        gsh = g < 0.0f ? y : 1.0f - y;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        p.gv[(size_t)r * PF_HC + s * H + i] = __float2half(gsh * __half2float(p.val[(size_t)r * H + i]));
}

// short conv over the sequence: ext = [9 state rows][S gvn rows]; out = gv + silu(conv); hx += out. grid (HC/256, S)
struct PfPleConvP
{
    const half* ext;
    const half* gv;
    const half* cw;
    half* hx;
};
KERNEL void __launch_bounds__(256) pf_ple_conv(PfPleConvP p)
{
    PDL_START();
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y, HC = PF_HC;
    const half* e = p.ext + (size_t)r * HC + c; // ext row r = input row r - 9
    float acc = __half2float(p.cw[c * 4 + 0]) * __half2float(e[0]);
    acc = acc + __half2float(p.cw[c * 4 + 1]) * __half2float(e[3 * HC]);
    acc = acc + __half2float(p.cw[c * 4 + 2]) * __half2float(e[6 * HC]);
    acc = acc + __half2float(p.cw[c * 4 + 3]) * __half2float(e[9 * HC]);
    half cv = __float2half(acc);
    half o = __hadd(p.gv[(size_t)r * HC + c], hsilu(cv));
    size_t hi = (size_t)r * HC + c;
    p.hx[hi] = __hadd(p.hx[hi], o);
}
