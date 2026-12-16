// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Chunked prefill: S rows (positions p0 .. p0 + S - 1) per kernel. The dense projections run as cuBLAS FP16 GEMMs on
// cached FP16 weights (host side); these kernels are the per-row glue, the sequential Gated DeltaNet scan, causal /
// QSA attention and the grouped routed-expert GEMM. Every kernel leaves the decode state (KV, indexer keys, DeltaNet
// state, conv / PLE states) exactly where S decode steps would. Included by kernels.cu.
#pragma once
#include <mma.h>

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

// ------------------------------------------------------------------------------------------------- attention
// attn_prep for row r (position p0 + r): grid (18, S), 64 threads
struct PfAttnPrepP
{
    AttnPrepP a; // qg / kv / qk / q at row 0; prm unused
    int p0;
    const int* pt; // page table of the KV rows (nullptr: contiguous)
};
template <int KQ>
__device__ __forceinline__ void pf_attn_prep(const PfAttnPrepP& pp)
{
    constexpr int HD = 256, RD = 64, NH = 16, NKV = 2, ID = 128, IH = 4;
    constexpr int ROW = kv_row_bytes<HD, KQ>();
    const AttnPrepP& p = pp.a;
    __shared__ float red[33];
    __shared__ float normed[HD];
    const int lid = threadIdx.x, hh = blockIdx.x, r = blockIdx.y;
    const int pos = pp.p0 + r;
    const bool isq = hh < NH;
    const int j = isq ? 0 : hh - NH;
    const half* qg = p.qg + (size_t)r * NH * 2 * HD;
    const half* kv = p.kv + (size_t)r * 2 * NKV * HD;
    const half* xr = isq ? qg + hh * 2 * HD : kv + j * HD;
    const half* wr = isq ? p.qn : p.kn;
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        tx[i] = __half2float(xr[lid * 4 + i]);
        acc += tx[i] * tx[i];
    }
    acc = block_sum(acc, red);
    float inv = rsqrtf(acc / HD + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(wr[lid * 4 + i]))));
    __syncthreads();
    constexpr int HALF = RD / 2;
    float o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int d = lid * 4 + i;
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float inv_freq = exp2f(-(float(dd) / float(HALF)) * p.rb);
            float th = float(pos) * inv_freq, cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            rv = normed[d];
        o[i] = __half2float(__float2half(rv));
    }
    if (isq)
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            p.q[((size_t)r * NH + hh) * HD + lid * 4 + i] = __float2half(o[i]);
        return;
    }
    const size_t pr = kv_row(pp.pt, pos);
    kv_put4<HD, KQ>(p.kc + ((size_t)j * p.cap + pr) * ROW, lid, o);
    float vv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        vv[i] = __half2float(kv[NKV * HD + j * HD + lid * 4 + i]);
    kv_put4<HD, KQ>(p.vc + ((size_t)j * p.cap + pr) * ROW, lid, vv);
    if (j == 0 && p.ik != nullptr)
        for (int d = lid; d < ID; d += blockDim.x)
            p.ik[ik_row(pos) * ID + d] = p.qk[(size_t)r * 640 + IH * ID + d]; // ring (IK_RING)
}
KERNEL void __launch_bounds__(64) pf_attn_prep_f16(PfAttnPrepP p)
{
    PDL_START();
    pf_attn_prep<0>(p);
}
KERNEL void __launch_bounds__(64) pf_attn_prep_q8(PfAttnPrepP p)
{
    PDL_START();
    pf_attn_prep<32>(p);
}

// group keys g0 .. g0 + gridDim.x - 1 (idx_group_key with g from the block index)
struct PfGroupP
{
    IdxGroupP a;
    int g0;
    const int* pt; // page table (nullptr: contiguous)
};
KERNEL void __launch_bounds__(32) pf_group_key(PfGroupP pp)
{
    PDL_START();
    constexpr int ID = 128, RD = 64, HALF = 32;
    const IdxGroupP& p = pp.a;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, g = pp.g0 + blockIdx.x;
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int d = lid * 4 + i;
        float t = 0.0f;
        for (int r = 0; r < 4; ++r)
            t = __half2float(p.ik[ik_row(g * 4 + r) * ID + d]) + t; // ring (IK_RING)
        tx[i] = __half2float(__float2half(t * 0.25f));
        acc += tx[i] * tx[i];
    }
    acc = warp_sum(acc);
    float inv = rsqrtf(acc / ID + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(p.w[lid * 4 + i]))));
    __syncwarp();
    for (int d = lid; d < ID; d += 32)
    {
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float e = float(2 * dd) / float(RD);
            float invf = 1.0f / powf(p.theta, e);
            float f = float(g * 4) * invf;
            float cs = cosf(f), sn = sinf(f);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x2 * cs + x1 * sn;
        }
        else
            rv = normed[d];
        p.kg[kv_grp(pp.pt, g) * ID + d] = __float2half(rv);
    }
}

// indexer queries per row: grid (4, S)
struct PfIdxQP
{
    IdxQP a; // qk at row 0 (row stride 640), iq [S][4][128]
    int p0;
};
KERNEL void __launch_bounds__(32) pf_idx_q(PfIdxQP pp)
{
    PDL_START();
    constexpr int ID = 128, RD = 64, HALF = 32;
    const IdxQP& p = pp.a;
    __shared__ float normed[ID];
    const int lid = threadIdx.x, h = blockIdx.x, r = blockIdx.y, pos = pp.p0 + r;
    float tx[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        tx[i] = __half2float(p.qk[(size_t)r * 640 + h * ID + lid * 4 + i]);
        acc += tx[i] * tx[i];
    }
    acc = warp_sum(acc);
    float inv = rsqrtf(acc / ID + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        normed[lid * 4 + i] = __half2float(__float2half(tx[i] * inv * (1.0f + __half2float(p.w[lid * 4 + i]))));
    __syncwarp();
    for (int d = lid; d < ID; d += 32)
    {
        float rv;
        if (d < RD)
        {
            int dd = d < HALF ? d : d - HALF;
            float inv_freq = exp2f(-(float(dd) / float(HALF)) * p.rb);
            float th = float(pos) * inv_freq, cs, sn;
            sincosf(th, &sn, &cs);
            float x1 = normed[dd], x2 = normed[dd + HALF];
            rv = d < HALF ? x1 * cs - x2 * sn : x1 * sn + x2 * cs;
        }
        else
            rv = normed[d];
        p.iq[((size_t)r * 4 + h) * ID + d] = __float2half(rv);
    }
}

// per-row QSA selection from the head scores sc4 [S * 4][ldg] (fp32 dot products iq . kg from a GEMM): row r at
// position p = p0 + r has ng = (p + 1) / 4 complete groups; sparse when ng > 512: score[g] = sum_h relu(sc4) / sqrt(128),
// top 512 groups (descending, ties to the lower index) -> toks[r][i 4 + j] = 4 g_i + j, then the tail 4 ng .. p.
// grid (S), 1024 threads. Dense rows: nothing written (the attention kernel iterates 0 .. p).
struct PfSelectP
{
    float* sc4;
    int* toks; // [S][2048 + 4]
    float* sc; // unused
    int ldg;
    int p0;
    float isq;
};
KERNEL void __launch_bounds__(1024) pf_idx_select(PfSelectP p)
{
    PDL_START();
    constexpr int KG = 512;
    __shared__ unsigned int hist[256];
    __shared__ unsigned int sh_cnt, sh_prefix, sh_need;
    __shared__ unsigned int chunk_eq[1024];
    __shared__ unsigned long long sel[KG];
    const unsigned tid = threadIdx.x;
    const int r = blockIdx.x, T = p.p0 + r + 1, ng = T / 4;
    if (ng <= KG)
        return;
    // the combined score of group g goes over head 0's score of g (read first by the same thread)
    float* sc = p.sc4 + (size_t)r * 4 * p.ldg;
    for (int g = tid; g < ng; g += 1024)
    {
        const float* s4 = p.sc4 + (size_t)r * 4 * p.ldg + g;
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h)
            tot = fmaxf(s4[(size_t)h * p.ldg], 0.0f) + tot;
        sc[g] = tot / p.isq;
    }
    __syncthreads();
    auto keyf = [&](int i) -> unsigned {
        unsigned b = __float_as_uint(sc[i]);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    };
    unsigned prefix = 0, pmask = 0, need = KG;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        if (tid < 256)
            hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < ng; i += 1024)
        {
            unsigned k = keyf(i);
            if ((k & pmask) == prefix)
                atomicAdd(&hist[(k >> shift) & 0xFF], 1u);
        }
        __syncthreads();
        if (tid == 0)
        {
            unsigned acc = 0;
            int bsel = 0;
            for (int bkt = 255; bkt >= 0; bkt--)
            {
                unsigned hb = hist[bkt];
                if (acc + hb >= need)
                {
                    bsel = bkt;
                    break;
                }
                acc += hb;
            }
            sh_prefix = prefix | (unsigned(bsel) << shift);
            sh_need = need - acc;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
        pmask |= 0xFFu << shift;
    }
    const int per = (ng + 1023) / 1024;
    const int i0 = tid * per, i1 = min(ng, i0 + per);
    unsigned neq = 0;
    for (int i = i0; i < i1; i++)
        neq += keyf(i) == prefix ? 1u : 0u;
    chunk_eq[tid] = neq;
    if (tid == 0)
        sh_cnt = 0;
    __syncthreads();
    unsigned before = 0;
    for (unsigned t = 0; t < tid; t++)
        before += chunk_eq[t];
    for (int i = i0; i < i1; i++)
    {
        unsigned k = keyf(i);
        bool take = k > prefix;
        if (k == prefix)
        {
            take = before < need;
            before++;
        }
        if (take)
        {
            unsigned slot = atomicAdd(&sh_cnt, 1u);
            sel[slot] = ((unsigned long long)k << 32) | (unsigned long long)(0xFFFFFFFFu - unsigned(i));
        }
    }
    __syncthreads();
    for (unsigned k = 2; k <= KG; k <<= 1)
    {
        for (unsigned j = k >> 1; j > 0; j >>= 1)
        {
            if (tid < KG / 2)
            {
                unsigned i = 2 * j * (tid / j) + (tid % j);
                unsigned q = i + j;
                unsigned long long a = sel[i], c = sel[q];
                bool desc = (i & k) == 0;
                if (desc ? (a < c) : (a > c))
                {
                    sel[i] = c;
                    sel[q] = a;
                }
            }
            __syncthreads();
        }
    }
    int* toks = p.toks + (size_t)r * (KG * 4 + 4);
    if (tid < KG)
    {
        unsigned gi = 0xFFFFFFFFu - unsigned(sel[tid] & 0xFFFFFFFFull);
        for (int j = 0; j < 4; j++)
            toks[tid * 4 + j] = int(gi * 4 + j);
    }
    if ((int)tid < T - ng * 4)
        toks[KG * 4 + tid] = ng * 4 + tid;
}

// causal attention of row r (position p = p0 + r) for the 8 query heads of kv head blockIdx.x: dense over 0 .. p, or
// (ng > 512) over the row's QSA selection; warp w = query head kvh 8 + w; online softmax over its keys (lane: 8 dims);
// og = fp16(o) * sigmoid(gate). grid (2, S), 256 threads.
struct PfAttnP
{
    const half* q;   // [S][16][256]
    const uint8_t* kc;
    const uint8_t* vc;
    const int* toks; // [S][2052]
    const half* qg;  // [S][16][512]
    half* og;        // [S][4096]
    float scale;
    int cap;
    int p0;
    int S;
    const int* pt; // page table of the KV rows (nullptr: contiguous)
    int ctx;       // tokens a row may see at most (group bitmaps; 0: cap)
};
// dense rows: block (kv head, tile of AR rows), warp = query head; the K / V of a key are loaded once for the AR
// rows (causal: row r only takes keys <= its position). Rows past 2051 tokens (QSA): one row per block iteration.
constexpr int AR = 8;
template <int KQ>
__device__ __forceinline__ void pf_attn(const PfAttnP& p, int S)
{
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512;
    const int kvh = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * 8 + warp;
    const int r0 = blockIdx.y * AR, rn = min(AR, S - r0);
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    auto finish = [&](int r, float l, const float* o) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int d = lane * 8 + j;
            half ov = __float2half(o[j] / l);
            p.og[((size_t)r * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)r * 16 + head) * 2 * D + D + d]));
        }
    };
    auto loadq = [&](int r, float* qv) {
        uint4 v = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * 16 + head) * D + lane * 8);
        const half2* hh = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float2 f = __half22float2(hh[k]);
            qv[2 * k] = f.x * p.scale;
            qv[2 * k + 1] = f.y * p.scale;
        }
    };
    // dense part: rows whose context has <= 512 complete groups
    int nd = 0;
    while (nd < rn && (p.p0 + r0 + nd + 1) / 4 <= KG)
        ++nd;
    if (nd > 0)
    {
        float qv[AR][8], m[AR], l[AR], o[AR][8];
#pragma unroll
        for (int a = 0; a < AR; ++a)
        {
            if (a < nd)
                loadq(r0 + a, qv[a]);
            m[a] = -INFINITY;
            l[a] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                o[a][j] = 0.0f;
        }
        const int last = p.p0 + r0 + nd - 1; // the last row's position: keys 0 .. last
        for (int i = 0; i <= last; ++i)
        {
            float kk[8], vv[8];
            const size_t pi = kv_row(p.pt, i);
            kv_get8<KQ>(kb + pi * ROW, lane * 8, kk);
            kv_get8<KQ>(vb + pi * ROW, lane * 8, vv);
            float sc[AR];
#pragma unroll
            for (int a = 0; a < AR; ++a)
            {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    d = fmaf(qv[a][j], kk[j], d);
                sc[a] = d;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int a = 0; a < AR; ++a)
                    sc[a] += __shfl_xor_sync(0xffffffffu, sc[a], off);
#pragma unroll
            for (int a = 0; a < AR; ++a)
            {
                if (a >= nd || i > p.p0 + r0 + a)
                    continue;
                float nm = fmaxf(m[a], sc[a]);
                float f = __expf(m[a] - nm), e = __expf(sc[a] - nm);
                m[a] = nm;
                l[a] = l[a] * f + e;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    o[a][j] = o[a][j] * f + e * vv[j];
            }
        }
#pragma unroll
        for (int a = 0; a < AR; ++a)
            if (a < nd)
                finish(r0 + a, l[a], o[a]);
    }
    // sparse rows
    for (int a = nd; a < rn; ++a)
    {
        const int r = r0 + a, T = p.p0 + r + 1, ng = T / 4;
        const int n = KG * 4 + (T - ng * 4);
        const int* toks = p.toks + (size_t)r * (KG * 4 + 4);
        float qv[8];
        loadq(r, qv);
        float mm = -INFINITY, ll = 0.0f, oo[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 0; i < n; ++i)
        {
            const size_t ps = kv_row(p.pt, toks[i]);
            float kk[8], vv[8];
            kv_get8<KQ>(kb + ps * ROW, lane * 8, kk);
            kv_get8<KQ>(vb + ps * ROW, lane * 8, vv);
            float sc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sc = fmaf(qv[j], kk[j], sc);
            sc = warp_sum(sc);
            float nm = fmaxf(mm, sc);
            float f = __expf(mm - nm), e = __expf(sc - nm);
            mm = nm;
            ll = ll * f + e;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                oo[j] = oo[j] * f + e * vv[j];
        }
        finish(r, ll, oo);
    }
}
KERNEL void __launch_bounds__(256) pf_attn_f16(PfAttnP p)
{
    PDL_START();
    pf_attn<0>(p, p.S);
}
KERNEL void __launch_bounds__(256) pf_attn_q8(PfAttnP p)
{
    PDL_START();
    pf_attn<32>(p, p.S);
}

// ------------------------------------------------------------------------------------------------- MoE
// router softmax + top 8 per row (router_topk with the row from blockIdx.x; logits row stride 260)
struct PfRouterP
{
    const half* logits;
    int* idx;
    float* w;
};
KERNEL void __launch_bounds__(256) pf_router_topk(PfRouterP p)
{
    PDL_START();
    __shared__ float red[33];
    __shared__ float cv[64];
    __shared__ int ci[64];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float l = __half2float(p.logits[(size_t)r * 260 + tid]);
    float m = warp_max(l);
    if (lane == 0)
        red[warp] = m;
    __syncthreads();
    float mm = red[0];
    for (int i = 1; i < 8; ++i)
        mm = fmaxf(mm, red[i]);
    __syncthreads();
    float e = expf(l - mm);
    float s = block_sum(e, red);
    float cur = e / s;
    for (int k = 0; k < 8; ++k)
    {
        float v = cur;
        int i = tid;
        warp_argmax(v, i);
        if (lane == 0)
        {
            cv[warp * 8 + k] = v;
            ci[warp * 8 + k] = i;
        }
        if (tid == i)
            cur = -1.0f;
    }
    __syncthreads();
    if (warp != 0)
        return;
    float c0 = cv[lane], c1 = cv[32 + lane];
    int i0 = ci[lane], i1 = ci[32 + lane];
    float topv[8];
    int topi[8];
    for (int k = 0; k < 8; ++k)
    {
        bool first = c0 > c1 || (c0 == c1 && i0 < i1);
        float v = first ? c0 : c1;
        int i = first ? i0 : i1;
        warp_argmax(v, i);
        topv[k] = v;
        topi[k] = i;
        if (i0 == i)
            c0 = -2.0f;
        if (i1 == i)
            c1 = -2.0f;
    }
    if (lane == 0)
    {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k)
            sum += topv[k];
        for (int k = 0; k < 8; ++k)
        {
            p.idx[r * 8 + k] = topi[k];
            // fp16 weight as in decode, kept as float for the GEMM epilogue
            p.w[r * 8 + k] = __half2float(__float2half(topv[k] / sum));
        }
    }
}

// trellis input rotation of every row: grid (S), 256 threads
KERNEL void __launch_bounds__(256) pf_had(HadP p)
{
    PDL_START();
    __shared__ float scratch[2048];
    const int t = threadIdx.x;
    const size_t r = blockIdx.x;
    float v[8];
    uint4 packed = *reinterpret_cast<const uint4*>(p.x + r * 2048 + t * 8);
    const half2* h2 = reinterpret_cast<const half2*>(&packed);
    uint2 sg = *reinterpret_cast<const uint2*>(p.sign + t * 8);
    const int8_t* s8 = reinterpret_cast<const int8_t*>(&sg);
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f = __half22float2(h2[i]);
        v[2 * i] = f.x * float(s8[2 * i]);
        v[2 * i + 1] = f.y * float(s8[2 * i + 1]);
    }
    tr::groupRotate<2048>(v, scratch, t);
    uint4 result;
    half2* r2 = reinterpret_cast<half2*>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r2[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    *reinterpret_cast<uint4*>(p.xr + r * 2048 + t * 8) = result;
}

// group plan of the S * 8 (row, expert) pairs: counts, offsets / tile offsets (tile = kM pairs), pairs sorted by expert
struct PfPlanP
{
    const int* idx;   // [pairs]
    int* counts;      // [256]
    int* cursor;      // [256]
    int* offsets;     // [257]
    int* tiles;       // [257]
    int* sorted;      // [pairs]
    int pairs;
    int tile;
};
KERNEL void __launch_bounds__(256) pf_plan_count(PfPlanP p)
{
    PDL_START();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.pairs)
        atomicAdd(&p.counts[p.idx[i]], 1);
}
KERNEL void __launch_bounds__(32) pf_plan_scan(PfPlanP p)
{
    PDL_START();
    if (threadIdx.x != 0)
        return;
    int off = 0, tiles = 0;
    for (int e = 0; e < 256; ++e)
    {
        p.offsets[e] = off;
        p.cursor[e] = off;
        p.tiles[e] = tiles;
        off += p.counts[e];
        tiles += (p.counts[e] + p.tile - 1) / p.tile;
        p.counts[e] = 0; // ready for the next plan
    }
    p.offsets[256] = off;
    p.tiles[256] = tiles;
}
// tile table for another tile size from the offsets (same sorted pairs)
KERNEL void __launch_bounds__(32) pf_plan_tiles(PfPlanP p)
{
    PDL_START();
    if (threadIdx.x != 0)
        return;
    int tiles = 0;
    for (int e = 0; e < 256; ++e)
    {
        p.tiles[e] = tiles;
        tiles += (p.offsets[e + 1] - p.offsets[e] + p.tile - 1) / p.tile;
    }
    p.tiles[256] = tiles;
}
KERNEL void __launch_bounds__(256) pf_plan_scatter(PfPlanP p)
{
    PDL_START();
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < p.pairs)
        p.sorted[atomicAdd(&p.cursor[p.idx[i]], 1)] = i;
}

// routed-expert activation of every pair (exp_act per pair, fp16 output for the grouped down GEMM): grid (pairs)
struct PfActP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* gu;
    half* act;
};
KERNEL void __launch_bounds__(256) pf_exp_act(PfActP p)
{
    PDL_START();
    __shared__ float a[512];
    const size_t k = blockIdx.x;
    const int e = p.idx[k], f = p.fmt[e];
    if (p.rec[e] == 0)
        return; // expert not in this round (offload prefill rounds)
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[e]);
    const int8_t* sign = reinterpret_cast<const int8_t*>(base + rec_layout(f).dns + 4 * 2048);
    for (int i = tid; i < 512; i += 256)
    {
        half g = __float2half(p.gu[k * 1024 + i]), u = __float2half(p.gu[k * 1024 + 512 + i]);
        half sgm = __float2half(1.0f / (1.0f + expf(-__half2float(g))));
        half sl = __float2half(__half2float(g) * __half2float(sgm));
        float h = __half2float(__float2half(__half2float(sl) * __half2float(u)));
        a[i] = trel ? h * float(sign[i]) : h;
    }
    __syncthreads();
    if (trel)
    {
        for (int hs = 1; hs < 512; hs <<= 1)
        {
            int i = (tid / hs) * 2 * hs + tid % hs;
            float x0 = a[i], x1 = a[i + hs];
            a[i] = x0 + x1;
            a[i + hs] = x0 - x1;
            __syncthreads();
        }
    }
    const float nrm = trel ? rsqrtf(512.0f) : 1.0f;
    for (int i = tid; i < 512; i += 256)
        p.act[k * 512 + i] = __float2half(a[i] * nrm);
}

// Grouped routed-expert GEMM (from the Micrinf authors' own offload-MoE kernels): one block = one expert's tile of up
// to kM pairs x 128 output rows; weight tiles of every record format dequantized into shared memory (trellis decoded),
// WMMA FP16 with f32 accumulation, double-buffered K steps of 64. Gate/up: X = the pair's token row (rotated for
// trellis records), out gu f32 [pairs][1024]. Down: X = act [pairs][512], out y fp16 [pairs][2048] = W act * w.
constexpr int GT_K = 64;
constexpr int GT_LD = GT_K + 8;
constexpr int GT_THREADS = 128;

// K-bit trellis rows (K = 6, 3, 2) of a weight tile: thread t decodes 32 weights of row t / 2 (states offset ..
// offset + 31 of segment k0 / 128). offset is a multiple of 32, so their bits start at word K offset / 32 of the
// segment's stream and the bit positions below are compile-time constants (the words stay in registers); unscaled
// codebook values (the row scale is applied to the GEMM output).
template <int K>
__device__ __forceinline__ void gt_load_trellis_k(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    const int t = threadIdx.x % GT_THREADS;
    constexpr int kWords = tr::trellisWordsK<K>();
    constexpr int kTileWords = (31 * K + 16 + 31) / 32 + 1;
    int n = t / 2, segments = cols / 128, offset = k0 % 128 + (t % 2) * 32;
    long long row = row0 + n;
    int first = K * (offset / 32);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(values) + tr::trellisWord(int(row), 0, k0 / 128, kWords, segments);
    uint32_t word[kTileWords];
#pragma unroll
    for (int i = 0; i < kTileWords; ++i)
        word[i] = first + i < kWords ? __ldg(w + (first + i) * 4 * segments) : 0u;
    half2 out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        constexpr int kStep = 2 * K;
        const int b0 = kStep * j, b1 = b0 + K;
        uint32_t s0 = __funnelshift_r(word[b0 / 32], word[b0 / 32 + 1], b0 % 32) & 0xffffu;
        uint32_t s1 = __funnelshift_r(word[b1 / 32], word[b1 / 32 + 1], b1 % 32) & 0xffffu;
        out[j] = tr::mul1Pair(s0, s1);
    }
    uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + (t % 2) * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j] = *reinterpret_cast<const uint4*>(&out[4 * j]);
}

// The 3- / 2-bit tile loaders as calls: inlined, their registers would push the grouped GEMMs of the other formats
// into spills (64-register budget).
template <int K>
__device__ __noinline__ void gt_load_trellis_k_call(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    gt_load_trellis_k<K>(values, row0, k0, cols, tile);
}

// fmt2 tail-biting rows of N bits per segment: thread t decodes the 32 states offset .. offset + 31 of row t / 2
// (offset = k0 % 128 + (t % 2) 32). Their windows start at bit offset N / 128 = (offset / 32) N / 4 of the segment
// (a multiple of 16), so the in-word shift S is 0 or 16 (a template argument: the bit positions stay compile-time
// constants); the words wrap modulo N / 32. Codebook mul1, or 3INST when INST.
template <int N, int S, bool INST>
__device__ __forceinline__ void gt_load_trellis_tb(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    const int t = threadIdx.x % GT_THREADS;
    constexpr int kWords = N / 32;
    constexpr int kTileWords = (S + tr::tbPos<N>(31)) / 32 + 2;
    const int n = t / 2, segments = cols / 128, offset = k0 % 128 + (t % 2) * 32;
    const long long row = row0 + n;
    const int first = (offset / 32) * (N / 4) / 32;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(values) + tr::trellisWord(int(row), 0, k0 / 128, kWords, segments);
    uint32_t word[kTileWords];
#pragma unroll
    for (int i = 0; i < kTileWords; ++i)
    {
        int wi = first + i;
        wi = wi >= kWords ? wi - kWords : wi;
        word[i] = __ldg(w + wi * 4 * segments);
    }
    half2 out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        const int b0 = S + tr::tbPos<N>(2 * j), b1 = S + tr::tbPos<N>(2 * j + 1);
        uint32_t s0 = __funnelshift_r(word[b0 / 32], word[b0 / 32 + 1], b0 % 32) & 0xffffu;
        uint32_t s1 = __funnelshift_r(word[b1 / 32], word[b1 / 32 + 1], b1 % 32) & 0xffffu;
        out[j] = tr::cbPair<INST, N>(s0, s1);
    }
    uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + (t % 2) * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[j] = *reinterpret_cast<const uint4*>(&out[4 * j]);
}
// as calls (register budget of the grouped GEMMs, as the 3- / 2-bit loaders), one per (N, S, codebook)
template <int N, int S, bool INST>
__device__ __noinline__ void gt_load_trellis_tb_call(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    gt_load_trellis_tb<N, S, INST>(values, row0, k0, cols, tile);
}
template <int N, bool INST = false>
__device__ __forceinline__ void gt_load_trellis_tb_any(const uint8_t* values, int row0, int k0, int cols, half* tile)
{
    const int offset = k0 % 128 + (threadIdx.x % GT_THREADS % 2) * 32;
    if ((offset / 32) * (N / 4) % 32 == 0)
        gt_load_trellis_tb_call<N, 0, INST>(values, row0, k0, cols, tile);
    else
        gt_load_trellis_tb_call<N, 16, INST>(values, row0, k0, cols, tile);
}
// fmt2 part of rate code c: 3INST (inst: codes <= the store's c_inst3_max) or mul1
__device__ __forceinline__ void gt_load_trellis_tb_c(int c, bool inst, const uint8_t* values, int row0, int k0, int cols,
    half* tile)
{
    if (inst)
    {
        switch (c)
        {
        case 0: gt_load_trellis_tb_any<192, true>(values, row0, k0, cols, tile); break;
        case 1: gt_load_trellis_tb_any<256, true>(values, row0, k0, cols, tile); break;
        case 2: gt_load_trellis_tb_any<320, true>(values, row0, k0, cols, tile); break;
        case 3: gt_load_trellis_tb_any<384, true>(values, row0, k0, cols, tile); break;
        case 4: gt_load_trellis_tb_any<448, true>(values, row0, k0, cols, tile); break;
        case 5: gt_load_trellis_tb_any<512, true>(values, row0, k0, cols, tile); break;
        case 6: gt_load_trellis_tb_any<640, true>(values, row0, k0, cols, tile); break;
        case 7: gt_load_trellis_tb_any<768, true>(values, row0, k0, cols, tile); break;
        case 8: gt_load_trellis_tb_any<896, true>(values, row0, k0, cols, tile); break;
        default: gt_load_trellis_tb_any<1024, true>(values, row0, k0, cols, tile); break;
        }
        return;
    }
    switch (c)
    {
    case 0: gt_load_trellis_tb_any<192>(values, row0, k0, cols, tile); break;
    case 1: gt_load_trellis_tb_any<256>(values, row0, k0, cols, tile); break;
    case 2: gt_load_trellis_tb_any<320>(values, row0, k0, cols, tile); break;
    case 3: gt_load_trellis_tb_any<384>(values, row0, k0, cols, tile); break;
    case 4: gt_load_trellis_tb_any<448>(values, row0, k0, cols, tile); break;
    case 5: gt_load_trellis_tb_any<512>(values, row0, k0, cols, tile); break;
    case 6: gt_load_trellis_tb_any<640>(values, row0, k0, cols, tile); break;
    case 7: gt_load_trellis_tb_any<768>(values, row0, k0, cols, tile); break;
    case 8: gt_load_trellis_tb_any<896>(values, row0, k0, cols, tile); break;
    default: gt_load_trellis_tb_any<1024>(values, row0, k0, cols, tile); break;
    }
}

// Weight tile (128 rows x GT_K) of a grouped GEMM step into shared memory; trellis rows unscaled (the row scale is
// applied to the GEMM output).
__device__ __forceinline__ void gt_load_weight(int format, const uint8_t* values, const uint8_t* scales, int row0, int k0,
    int cols, half* tile)
{
    const int t = threadIdx.x % GT_THREADS;
    if (tr::isTB(format))
        gt_load_trellis_tb_c(tr::tbCode(format), tr::isInstPart(format), values, row0, k0, cols, tile);
    else if (format == tr::kINT8)
    {
        const half* s = reinterpret_cast<const half*>(scales);
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int idx = t + GT_THREADS * i, n = idx / 4, part = idx % 4;
            long long row = row0 + n;
            uint4 packed = __ldg(reinterpret_cast<const uint4*>(values + row * cols + k0 + part * 16));
            half2 scale = __half2half2(s[row * (cols / 128) + k0 / 128]);
            const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
            half2 out[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                out[j] = __hmul2(__floats2half2_rn(float(q[2 * j]), float(q[2 * j + 1])), scale);
            uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + part * 16);
            dst[0] = *reinterpret_cast<const uint4*>(&out[0]);
            dst[1] = *reinterpret_cast<const uint4*>(&out[4]);
        }
    }
    else if (format == tr::kTRELLIS6)
        gt_load_trellis_k<6>(values, row0, k0, cols, tile);
    else if (format == tr::kTRELLIS3)
        gt_load_trellis_k_call<3>(values, row0, k0, cols, tile);
    else if (format == tr::kTRELLIS2)
        gt_load_trellis_k_call<2>(values, row0, k0, cols, tile);
    else if (format == tr::kTRELLIS)
    {
        int n = t / 2, segments = cols / 128, offset = k0 % 128 + (t % 2) * 32;
        long long row = row0 + n;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(values) + tr::trellisWord(int(row), offset / 8, k0 / 128, tr::kTRELLIS_WORDS, segments);
        uint32_t word[5];
#pragma unroll
        for (int i = 0; i < 5; ++i)
            word[i] = __ldg(w + i * 4 * segments);
        half2 out[16];
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            int a = 2 * j;
            uint32_t s0 = __funnelshift_r(word[a / 8], word[a / 8 + 1], 4 * (a % 8)) & 0xffffu;
            uint32_t s1 = __funnelshift_r(word[(a + 1) / 8], word[(a + 1) / 8 + 1], 4 * ((a + 1) % 8)) & 0xffffu;
            out[j] = tr::mul1Pair(s0, s1);
        }
        uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + (t % 2) * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            dst[j] = *reinterpret_cast<const uint4*>(&out[4 * j]);
    }
    else if (format == tr::kINT4)
    {
        const half2* params = reinterpret_cast<const half2*>(scales);
        int n = t / 2, part = t % 2;
        long long row = row0 + n;
        uint4 packed = __ldg(reinterpret_cast<const uint4*>(values + row * (cols / 2) + k0 / 2 + part * 16));
        float2 sm = __half22float2(params[row * (cols / 64) + k0 / 64]);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&packed);
        half2 out[16];
#pragma unroll
        for (int j = 0; j < 16; ++j)
            out[j] = __floats2half2_rn(float(q[j] & 15) * sm.x + sm.y, float(q[j] >> 4) * sm.x + sm.y);
        uint4* dst = reinterpret_cast<uint4*>(tile + n * GT_LD + part * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            dst[j] = *reinterpret_cast<const uint4*>(&out[4 * j]);
    }
    else
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int idx = t + GT_THREADS * i, n = idx / 8, part = idx % 8;
            *reinterpret_cast<uint4*>(tile + n * GT_LD + part * 8) = __ldg(
                reinterpret_cast<const uint4*>(values + ((long long)(row0 + n) * cols + k0 + part * 8) * (long long)sizeof(half)));
        }
    }
}

struct PfGroupedP
{
    const uint64_t* rec;
    const int* fmt;
    const half* x;      // gate/up: token rows [S][2048]; down: act [pairs][512]
    const half* xr;     // gate/up: rotated token rows (trellis records)
    const int* offsets; // [257]
    const int* tiles;   // [257]
    const int* sorted;  // [pairs]
    const float* w;     // down: routing weight per pair
    float* gu;          // gate/up output [pairs][1024]
    half* y;            // down output [pairs][2048]
};
template <bool kDown, int kM>
__device__ __forceinline__ void pf_grouped(const PfGroupedP& p)
{
    using namespace nvcuda;
    constexpr int kRows = 128;
    constexpr int kThreads = kRows * 2;
    constexpr int kWarps = kThreads / 32;
    constexpr int kTileHalves = kM * GT_LD + kRows * GT_LD;
    extern __shared__ __align__(32) uint8_t tileMemory[];
    half* tileBase = reinterpret_cast<half*>(tileMemory);
    float* tileOut = reinterpret_cast<float*>(tileMemory);
    __shared__ int routed[kM];
    const int work = blockIdx.x;
    if (work >= p.tiles[256])
        return;
    int lo = 0, hi = 255;
    while (lo < hi)
    {
        int mid = (lo + hi + 1) / 2;
        if (p.tiles[mid] <= work)
            lo = mid;
        else
            hi = mid - 1;
    }
    const int expert = lo;
    if (p.rec[expert] == 0)
        return; // expert not in this round (offload prefill rounds)
    const int first = p.offsets[expert] + (work - p.tiles[expert]) * kM;
    const int count = min(kM, p.offsets[expert + 1] - first);
    for (int i = threadIdx.x; i < kM; i += kThreads)
        routed[i] = i < count ? p.sorted[first + i] : -1;
    const int format = p.fmt[expert];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.rec[expert]);
    const RecLayout L = rec_layout(format);
    const uint8_t* values = base + (kDown ? L.dnv : L.guv);
    const uint8_t* scales = base + (kDown ? L.dns : L.gus);
    const int cols = kDown ? 512 : 2048;
    const bool trel = tr::isTrellis(format);
    const half* xs = kDown ? p.x : (trel ? p.xr : p.x);
    const int row0 = blockIdx.y * kRows;
    const int warp = threadIdx.x / 32;
    const int half64 = threadIdx.x / GT_THREADS;
    __syncthreads();
    constexpr int kFragM = kM == 16 ? 1 : kM / 32;
    constexpr int kFragN = kM == 16 ? 1 : 2;
    const int warpM = kM == 16 ? 0 : (warp / (kWarps / 2)) * (kM / 2);
    const int warpN = kM == 16 ? warp * 16 : (warp % (kWarps / 2)) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kFragM][kFragN];
#pragma unroll
    for (int i = 0; i < kFragM; ++i)
#pragma unroll
        for (int j = 0; j < kFragN; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);
    auto loadTiles = [&](int k0, int buffer) {
        half* tileX = tileBase + buffer * kTileHalves;
        for (int v = threadIdx.x; v < kM * 8; v += kThreads)
        {
            int m = v / 8, part = v % 8, rr = routed[m];
            uint4 value = make_uint4(0, 0, 0, 0);
            if (rr >= 0)
            {
                long long rowi = kDown ? rr : rr / 8;
                value = *reinterpret_cast<const uint4*>(xs + rowi * cols + k0 + part * 8);
            }
            *reinterpret_cast<uint4*>(&tileX[m * GT_LD + part * 8]) = value;
        }
        gt_load_weight(tr::partFormat(format, kDown), values, scales, row0 + 64 * half64, k0, cols, tileBase + buffer * kTileHalves + kM * GT_LD + 64 * half64 * GT_LD);
    };
    loadTiles(0, 0);
    __syncthreads();
    for (int k0 = 0, buffer = 0; k0 < cols; k0 += GT_K, buffer ^= 1)
    {

        const half* tileX = tileBase + buffer * kTileHalves;
        const half* tileW = tileX + kM * GT_LD;
#pragma unroll
        for (int kk = 0; kk < GT_K; kk += 16)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[kFragM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[kFragN];
#pragma unroll
            for (int i = 0; i < kFragM; ++i)
                wmma::load_matrix_sync(a[i], &tileX[(warpM + 16 * i) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int j = 0; j < kFragN; ++j)
                wmma::load_matrix_sync(b[j], &tileW[(warpN + 16 * j) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int i = 0; i < kFragM; ++i)
#pragma unroll
                for (int j = 0; j < kFragN; ++j)
                    wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        if (k0 + GT_K < cols)
            loadTiles(k0 + GT_K, buffer ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kFragM; ++i)
#pragma unroll
        for (int j = 0; j < kFragN; ++j)
            wmma::store_matrix_sync(&tileOut[(warpM + 16 * i) * kRows + warpN + 16 * j], acc[i][j], kRows, wmma::mem_row_major);
    __syncthreads();
    const float outScale = trel ? sqrtf(float(cols)) : 1.0f;
    const float* rowScale = reinterpret_cast<const float*>(scales) + row0;
    for (int i = threadIdx.x; i < kM * kRows; i += kThreads)
    {
        int m = i / kRows, n = i % kRows, rr = routed[m];
        if (rr < 0)
            continue;
        const float sc = trel ? outScale * rowScale[n] : 1.0f;
        if (kDown)
            p.y[(size_t)rr * 2048 + row0 + n] = __float2half(__half2float(__float2half(tileOut[i] * sc)) * p.w[rr]);
        else
            p.gu[(size_t)rr * 1024 + row0 + n] = tileOut[i] * sc;
    }
}
#define PF_GROUPED(name, DOWN, M)                                                                                      \
    KERNEL void __launch_bounds__(256, M >= 128 ? 2 : 4) name(PfGroupedP p)                                            \
    {                                                                                                                  \
        PDL_START();                                                                                                   \
        pf_grouped<DOWN, M>(p);                                                                                        \
    }
PF_GROUPED(pf_grouped_gu_16, false, 16)
PF_GROUPED(pf_grouped_gu_32, false, 32)
PF_GROUPED(pf_grouped_gu_64, false, 64)
PF_GROUPED(pf_grouped_gu_128, false, 128)
PF_GROUPED(pf_grouped_dn_16, true, 16)
PF_GROUPED(pf_grouped_dn_32, true, 32)
PF_GROUPED(pf_grouped_dn_64, true, 64)
PF_GROUPED(pf_grouped_dn_128, true, 128)

// end of the MoE block per row: acc = sum_k y[r 8 + k] (already weighted), z = acc + fp16(sigmoid(gate) sh),
// hx += fp16(z inj). gate logit = rl[r][256]. grid (H / 256, S)
struct PfCombineP
{
    const half* y;
    const half* rl;
    const half* sh;
    const half* inj;
    half* hx;
};
// Rows computed elsewhere (CPU experts, host-mapped) into their routed-pair rows of y. grid (n), 256 threads.
struct PfScatterP
{
    const half* src;
    const int* idx;
    half* y;
};
KERNEL void __launch_bounds__(256) pf_scatter_rows(PfScatterP p)
{
    PDL_START();
    const int r = blockIdx.x;
    const uint4* s = reinterpret_cast<const uint4*>(p.src + (size_t)r * PF_H);
    uint4* d = reinterpret_cast<uint4*>(p.y + (size_t)p.idx[r] * PF_H);
    for (int i = threadIdx.x; i < PF_H / 8; i += 256)
        d[i] = s[i];
}

KERNEL void __launch_bounds__(256) pf_combine(PfCombineP p)
{
    PDL_START();
    const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    half acc = __float2half(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k)
        acc = __hadd(p.y[((size_t)r * 8 + k) * PF_H + c], acc);
    half sg = hsig(p.rl[(size_t)r * 260 + 256]);
    half z = __hadd(acc, __hmul(sg, p.sh[(size_t)r * PF_H + c]));
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        size_t o = (size_t)r * PF_HC + s * PF_H + c;
        p.hx[o] = __hadd(p.hx[o], __hmul(z, p.inj[r * 4 + s]));
    }
}

// Tensor-core attention of one row (position p0 + r) for the 8 query heads of kv head blockIdx.x: Q (8 heads, padded to
// 16) x K^T and P x V with WMMA over tiles of 64 keys (gathered for QSA rows, 0 .. p for dense rows), the online
// softmax in shared memory, O accumulated in shared memory. grid (2, S), 128 threads (4 warps).
constexpr int TA_K = 64;      // keys per tile
constexpr int TA_LD = 256 + 8; // padded fp16 row
struct TaSmem
{
    half q[16 * TA_LD];
    half k[TA_K * TA_LD];
    half v[TA_K * TA_LD];
    float s[16 * TA_K];
    half pm[16 * (TA_K + 8)];
    float o[16 * 256];
    float m[16], l[16], alpha[16];
};
template <int KQ>
__device__ __forceinline__ void pf_attn_tc(const PfAttnP& p)
{
    using namespace nvcuda;
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512;
    extern __shared__ __align__(32) uint8_t smraw[];
    TaSmem& sm = *reinterpret_cast<TaSmem*>(smraw);
    const int kvh = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int pos = p.p0 + r, T = pos + 1, ng = T / 4;
    const bool sparse = ng > KG;
    const int n = sparse ? KG * 4 + (T - ng * 4) : T;
    const int* toks = p.toks + (size_t)r * (KG * 4 + 4);
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    // Q (scaled), rows 8..15 zero
    for (int e = tid; e < 16 * D / 8; e += 128)
    {
        int row = e / (D / 8), c = (e % (D / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row < 8)
        {
            uint4 raw = *reinterpret_cast<const uint4*>(p.q + ((size_t)r * 16 + kvh * 8 + row) * D + c);
            half2* h2 = reinterpret_cast<half2*>(&raw);
            const half2 sc = __float2half2_rn(p.scale);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                h2[j] = __hmul2(h2[j], sc);
            v = raw;
        }
        *reinterpret_cast<uint4*>(&sm.q[row * TA_LD + c]) = v;
    }
    for (int e = tid; e < 16 * D; e += 128)
        sm.o[e] = 0.0f;
    if (tid < 16)
    {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    for (int k0 = 0; k0 < n; k0 += TA_K)
    {
        const int kn = min(TA_K, n - k0);
        __syncthreads();
        // gather the K / V rows of the tile as fp16 (zero rows past kn): 64 keys x 8 chunks of 32 dims
        for (int e = tid; e < TA_K * 8; e += 128)
        {
            int kk = e >> 3, c = (e & 7) * 32;
            half* kd = &sm.k[kk * TA_LD + c];
            half* vd = &sm.v[kk * TA_LD + c];
            if (kk < kn)
            {
                const size_t ps = kv_row(p.pt, sparse ? toks[k0 + kk] : k0 + kk);
                const uint8_t* kr = kb + ps * ROW;
                const uint8_t* vr = vb + ps * ROW;
                if constexpr (KQ == 0)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        reinterpret_cast<uint4*>(kd)[j] = *reinterpret_cast<const uint4*>(kr + 2 * c + 16 * j);
                        reinterpret_cast<uint4*>(vd)[j] = *reinterpret_cast<const uint4*>(vr + 2 * c + 16 * j);
                    }
                }
                else
                {
                    const half2 ks = __half2half2(reinterpret_cast<const half*>(kr + D)[c / KQ]);
                    const half2 vs = __half2half2(reinterpret_cast<const half*>(vr + D)[c / KQ]);
                    // 32 int8 values per matrix: two 16-byte loads, half2 products (exact int8 x fp16, one rounding
                    // as before), 16-byte stores
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                    {
                        uint4 qk = *reinterpret_cast<const uint4*>(kr + c + 16 * j);
                        uint4 qv = *reinterpret_cast<const uint4*>(vr + c + 16 * j);
                        const int8_t* a = reinterpret_cast<const int8_t*>(&qk);
                        const int8_t* b = reinterpret_cast<const int8_t*>(&qv);
                        half2 ko[8], vo[8];
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                        {
                            ko[t] = __hmul2(__floats2half2_rn(float(a[2 * t]), float(a[2 * t + 1])), ks);
                            vo[t] = __hmul2(__floats2half2_rn(float(b[2 * t]), float(b[2 * t + 1])), vs);
                        }
                        reinterpret_cast<uint4*>(kd)[2 * j] = *reinterpret_cast<const uint4*>(&ko[0]);
                        reinterpret_cast<uint4*>(kd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&ko[4]);
                        reinterpret_cast<uint4*>(vd)[2 * j] = *reinterpret_cast<const uint4*>(&vo[0]);
                        reinterpret_cast<uint4*>(vd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&vo[4]);
                    }
                }
            }
            else
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    reinterpret_cast<uint4*>(kd)[j] = make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(vd)[j] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();
        // S[16][64] = Q K^T: warp w -> keys 16 w .. 16 w + 15
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
            for (int d0 = 0; d0 < D; d0 += 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                wmma::load_matrix_sync(a, &sm.q[d0], TA_LD);
                wmma::load_matrix_sync(b, &sm.k[(warp * 16) * TA_LD + d0], TA_LD);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&sm.s[warp * 16], acc, TA_K, wmma::mem_row_major);
        }
        __syncthreads();
        // online softmax: warp-per-row for rows 0..7 (2 rows per warp), lanes over 64 keys (2 each)
        for (int row = warp; row < 8; row += 4)
        {
            const int lane = tid & 31;
            float v0 = lane < kn ? sm.s[row * TA_K + lane] : -INFINITY;
            float v1 = lane + 32 < kn ? sm.s[row * TA_K + lane + 32] : -INFINITY;
            float mx = warp_max(fmaxf(v0, v1));
            float mold = sm.m[row];
            float mnew = fmaxf(mold, mx);
            float e0 = lane < kn ? __expf(v0 - mnew) : 0.0f;
            float e1 = lane + 32 < kn ? __expf(v1 - mnew) : 0.0f;
            float sum = warp_sum(e0 + e1);
            sm.pm[row * (TA_K + 8) + lane] = __float2half(e0);
            sm.pm[row * (TA_K + 8) + lane + 32] = __float2half(e1);
            if (lane == 0)
            {
                float a = __expf(mold - mnew);
                sm.alpha[row] = a;
                sm.l[row] = sm.l[row] * a + sum;
                sm.m[row] = mnew;
            }
        }
        for (int e = tid; e < 8 * (TA_K + 8); e += 128)
            sm.pm[8 * (TA_K + 8) + e] = __float2half(0.0f);
        __syncthreads();
        // O = O * alpha + P V: warp w -> dims 64 w .. 64 w + 63 (4 tiles of 16)
        for (int e = tid; e < 8 * D; e += 128)
            sm.o[e] *= sm.alpha[e / D];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int d0 = warp * 64 + j * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &sm.o[d0], D, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < TA_K; kk += 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm.pm[kk], TA_K + 8);
                wmma::load_matrix_sync(b, &sm.v[kk * TA_LD + d0], TA_LD);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(&sm.o[d0], acc, D, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int e = tid; e < 8 * D; e += 128)
    {
        int row = e / D, d = e % D;
        int head = kvh * 8 + row;
        half ov = __float2half(sm.o[e] / sm.l[row]);
        p.og[((size_t)r * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)r * 16 + head) * 2 * D + D + d]));
    }
}
// Two consecutive rows (A = position p, B = p + 1) per block: the 16 query rows of the MMA are A's 8 heads and B's 8
// heads, so every gathered K / V tile serves both. Phase 1 walks A's keys (B masked where its selection lacks the
// key), phase 2 the keys of B that A lacks (A masked). The QSA selections of adjacent rows overlap mostly, so the K / V
// traffic per row is about halved. Membership of key t for a row at position pos with ng groups: dense rows t <= pos;
// QSA rows t >= 4 ng (tail, t <= pos) or its group selected (a bitmap over groups in shared memory).
// Dynamic shared memory: TaSmem, then two bitmaps of gw words and B's extra key list (2052 ints).
__device__ __forceinline__ bool ta_member(int t, int pos, bool sparse, int ng, const uint32_t* bm)
{
    if (t > pos)
        return false;
    if (!sparse || t >= 4 * ng)
        return true;
    const int g = t >> 2;
    return (bm[g >> 5] >> (g & 31)) & 1u;
}
template <int KQ, int NT, int TK>
__device__ __forceinline__ void ta_gather(half* smk, half* smv, const uint8_t* kb, const uint8_t* vb, const int* keys,
    int k0, int kn, int tid, const int* pt)
{
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>();
    for (int e = tid; e < TK * 8; e += NT)
    {
        int kk = e >> 3, c = (e & 7) * 32;
        half* kd = &smk[kk * TA_LD + c];
        half* vd = &smv[kk * TA_LD + c];
        if (kk < kn)
        {
            const size_t ps = kv_row(pt, keys != nullptr ? keys[k0 + kk] : k0 + kk);
            const uint8_t* kr = kb + ps * ROW;
            const uint8_t* vr = vb + ps * ROW;
            if constexpr (KQ == 0)
            {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    reinterpret_cast<uint4*>(kd)[j] = *reinterpret_cast<const uint4*>(kr + 2 * c + 16 * j);
                    reinterpret_cast<uint4*>(vd)[j] = *reinterpret_cast<const uint4*>(vr + 2 * c + 16 * j);
                }
            }
            else
            {
                const half2 ks = __half2half2(reinterpret_cast<const half*>(kr + D)[c / KQ]);
                const half2 vs = __half2half2(reinterpret_cast<const half*>(vr + D)[c / KQ]);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    uint4 qk = *reinterpret_cast<const uint4*>(kr + c + 16 * j);
                    uint4 qv = *reinterpret_cast<const uint4*>(vr + c + 16 * j);
                    const int8_t* a = reinterpret_cast<const int8_t*>(&qk);
                    const int8_t* b = reinterpret_cast<const int8_t*>(&qv);
                    half2 ko[8], vo[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                    {
                        ko[t] = __hmul2(__floats2half2_rn(float(a[2 * t]), float(a[2 * t + 1])), ks);
                        vo[t] = __hmul2(__floats2half2_rn(float(b[2 * t]), float(b[2 * t + 1])), vs);
                    }
                    reinterpret_cast<uint4*>(kd)[2 * j] = *reinterpret_cast<const uint4*>(&ko[0]);
                    reinterpret_cast<uint4*>(kd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&ko[4]);
                    reinterpret_cast<uint4*>(vd)[2 * j] = *reinterpret_cast<const uint4*>(&vo[0]);
                    reinterpret_cast<uint4*>(vd)[2 * j + 1] = *reinterpret_cast<const uint4*>(&vo[4]);
                }
            }
        }
        else
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                reinterpret_cast<uint4*>(kd)[j] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(vd)[j] = make_uint4(0, 0, 0, 0);
            }
        }
    }
}
template <int R, int TK>
struct TaSmemR
{
    half q[8 * R * TA_LD];
    half k[TK * TA_LD];
    half v[TK * TA_LD];
    float s[8 * R * TK];
    half pm[8 * R * (TK + 8)];
    float o[8 * R * 256];
    float m[8 * R], l[8 * R], alpha[8 * R];
};
// R consecutive rows per block (positions p .. p + R - 1): the 8 R query rows (8 heads per row) share every gathered
// K / V tile. Phase i walks the keys of row i that rows 0 .. i-1 lack; each row masks the keys outside its own set.
// Dynamic shared memory: TaSmemR<R, TK>, R group bitmaps of gw words, one extra-key list (2052 ints).
template <int KQ, int R, int NT, int TK>
__device__ __forceinline__ void pf_attn_tcr(const PfAttnP& p)
{
    using namespace nvcuda;
    constexpr int D = 256, ROW = kv_row_bytes<D, KQ>(), KG = 512, QR = 8 * R, MT = QR / 16, NW = NT / 32;
    extern __shared__ __align__(32) uint8_t smraw[];
    TaSmemR<R, TK>& sm = *reinterpret_cast<TaSmemR<R, TK>*>(smraw);
    const int gw = ((p.ctx > 0 ? p.ctx : p.cap) / 4 + 31) / 32;
    uint32_t* bm = reinterpret_cast<uint32_t*>(smraw + sizeof(TaSmemR<R, TK>));
    int* extra = reinterpret_cast<int*>(bm + R * gw);
    __shared__ unsigned char mk[R][TK];
    __shared__ int nextra;
    __shared__ int rescale;
    const int kvh = blockIdx.x, r0 = R * blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nr = min(R, p.S - r0);
    int pos[R], ng[R], nk[R];
    bool sp[R];
    const int* toks[R];
    bool anysp = false;
#pragma unroll
    for (int j = 0; j < R; ++j)
    {
        pos[j] = p.p0 + r0 + j;
        ng[j] = (pos[j] + 1) / 4;
        sp[j] = j < nr && ng[j] > KG;
        nk[j] = j >= nr ? 0 : (sp[j] ? KG * 4 + (pos[j] + 1 - ng[j] * 4) : pos[j] + 1);
        toks[j] = p.toks + (size_t)(r0 + j) * (KG * 4 + 4);
        anysp |= sp[j];
    }
    const uint8_t* kb = p.kc + (size_t)kvh * p.cap * ROW;
    const uint8_t* vb = p.vc + (size_t)kvh * p.cap * ROW;
    if (anysp)
    {
        for (int i = tid; i < R * gw; i += NT)
            bm[i] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < R; ++j)
            if (sp[j])
                for (int i = tid; i < KG; i += NT)
                {
                    int g = toks[j][4 * i] >> 2;
                    atomicOr(&bm[j * gw + (g >> 5)], 1u << (g & 31));
                }
    }
    // Q (scaled): row 8 j + hd = head hd of row j (zero past nr)
    for (int e = tid; e < QR * D / 8; e += NT)
    {
        int row = e / (D / 8), c = (e % (D / 8)) * 8, j = row >> 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < nr)
        {
            uint4 raw = *reinterpret_cast<const uint4*>(p.q + ((size_t)(r0 + j) * 16 + kvh * 8 + (row & 7)) * D + c);
            half2* h2 = reinterpret_cast<half2*>(&raw);
            const half2 sc = __float2half2_rn(p.scale);
#pragma unroll
            for (int q = 0; q < 4; ++q)
                h2[q] = __hmul2(h2[q], sc);
            v = raw;
        }
        *reinterpret_cast<uint4*>(&sm.q[row * TA_LD + c]) = v;
    }
    for (int e = tid; e < QR * D; e += NT)
        sm.o[e] = 0.0f;
    if (tid < QR)
    {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    __syncthreads();
    for (int phase = 0; phase < nr; ++phase)
    {
        int n;
        const int* keys;
        if (phase == 0)
        {
            n = nk[0];
            keys = sp[0] ? toks[0] : nullptr;
        }
        else
        {
            // keys of row `phase` that the rows before it lack (ordered compaction by warp 0)
            if (warp == 0)
            {
                int cnt = 0;
                if (!sp[phase] && !sp[phase - 1])
                {
                    cnt = 1;
                    if (lane == 0)
                        extra[0] = pos[phase];
                }
                else
                {
                    for (int i0 = 0; i0 < nk[phase]; i0 += 32)
                    {
                        int i = i0 + lane;
                        int t = i < nk[phase] ? (sp[phase] ? toks[phase][i] : i) : 0;
                        bool take = i < nk[phase];
#pragma unroll
                        for (int j = 0; j < R; ++j)
                            if (j < phase)
                                take = take && !ta_member(t, pos[j], sp[j], ng[j], bm + j * gw);
                        unsigned bal = __ballot_sync(0xffffffffu, take);
                        if (take)
                            extra[cnt + __popc(bal & ((1u << lane) - 1u))] = t;
                        cnt += __popc(bal);
                    }
                }
                if (lane == 0)
                    nextra = cnt;
            }
            __syncthreads();
            n = nextra;
            keys = extra;
        }
        for (int k0 = 0; k0 < n; k0 += TK)
        {
            const int kn = min(TK, n - k0);
            __syncthreads();
            ta_gather<KQ, NT, TK>(sm.k, sm.v, kb, vb, keys, k0, kn, tid, p.pt);
            for (int kk = tid; kk < TK; kk += NT)
            {
                bool in = kk < kn;
                int t = in ? (keys != nullptr ? keys[k0 + kk] : k0 + kk) : 0;
#pragma unroll
                for (int j = 0; j < R; ++j)
                    mk[j][kk] = in && j < nr && j >= phase && (j == phase || ta_member(t, pos[j], sp[j], ng[j], bm + j * gw));
            }
            __syncthreads();
            for (int task = warp; task < MT * (TK / 16); task += NW)
            {
                const int mt = task / (TK / 16), kt = task % (TK / 16);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.0f);
#pragma unroll 4
                for (int d0 = 0; d0 < D; d0 += 16)
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                    wmma::load_matrix_sync(a, &sm.q[mt * 16 * TA_LD + d0], TA_LD);
                    wmma::load_matrix_sync(b, &sm.k[(kt * 16) * TA_LD + d0], TA_LD);
                    wmma::mma_sync(acc, a, b, acc);
                }
                wmma::store_matrix_sync(&sm.s[mt * 16 * TK + kt * 16], acc, TK, wmma::mem_row_major);
            }
            if (tid == 0)
                rescale = 0;
            __syncthreads();
            for (int row = warp; row < QR; row += NW)
            {
                const unsigned char* m = mk[row >> 3];
                const bool two = TK == 64;
                float v0 = m[lane] ? sm.s[row * TK + lane] : -INFINITY;
                float v1 = two && m[two ? lane + 32 : 0] ? sm.s[row * TK + (two ? lane + 32 : 0)] : -INFINITY;
                float mx = warp_max(fmaxf(v0, v1));
                float mold = sm.m[row];
                float mnew = fmaxf(mold, mx);
                bool live = mnew != -INFINITY;
                float e0 = m[lane] ? __expf(v0 - mnew) : 0.0f;
                float e1 = two && m[two ? lane + 32 : 0] ? __expf(v1 - mnew) : 0.0f;
                float sum = warp_sum(e0 + e1);
                sm.pm[row * (TK + 8) + lane] = __float2half(e0);
                if (two)
                    sm.pm[row * (TK + 8) + lane + 32] = __float2half(e1);
                if (lane == 0)
                {
                    float a = live ? __expf(mold - mnew) : 1.0f;
                    sm.alpha[row] = a;
                    if (a != 1.0f)
                        rescale = 1;
                    sm.l[row] = sm.l[row] * a + sum;
                    sm.m[row] = mnew;
                }
            }
            __syncthreads();
            // O *= alpha, skipped when no row's running max moved (block-uniform flag)
            if (rescale)
            {
                for (int e = tid; e < QR * D; e += NT)
                    sm.o[e] *= sm.alpha[e / D];
                __syncthreads();
            }
            for (int task = warp; task < MT * (D / 16); task += NW)
                {
                    const int mt = task / (D / 16), d0 = (task % (D / 16)) * 16;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                    wmma::load_matrix_sync(acc, &sm.o[mt * 16 * D + d0], D, wmma::mem_row_major);
#pragma unroll
                    for (int kk = 0; kk < TK; kk += 16)
                    {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                        wmma::load_matrix_sync(a, &sm.pm[mt * 16 * (TK + 8) + kk], TK + 8);
                        wmma::load_matrix_sync(b, &sm.v[kk * TA_LD + d0], TA_LD);
                        wmma::mma_sync(acc, a, b, acc);
                    }
                    wmma::store_matrix_sync(&sm.o[mt * 16 * D + d0], acc, D, wmma::mem_row_major);
                }
        }
    }
    __syncthreads();
    for (int e = tid; e < QR * D; e += NT)
    {
        int row = e / D, d = e % D, j = row >> 3;
        if (j >= nr)
            break;
        int rr = r0 + j;
        int head = kvh * 8 + (row & 7);
        half ov = __float2half(sm.o[e] / sm.l[row]);
        p.og[((size_t)rr * 16 + head) * D + d] = __hmul(ov, hsig(p.qg[((size_t)rr * 16 + head) * 2 * D + D + d]));
    }
}
KERNEL void __launch_bounds__(128) pf_attn_tc2_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 2, 128, 64>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc2_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 2, 128, 64>(p);
}
// 32-key tiles (GPUs with ~100 KB of shared memory per block, e.g. sm_86)
KERNEL void __launch_bounds__(128) pf_attn_tc2s_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 2, 128, 32>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc2s_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 2, 128, 32>(p);
}
KERNEL void __launch_bounds__(256) pf_attn_tc4_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<0, 4, 256, 32>(p);
}
KERNEL void __launch_bounds__(256) pf_attn_tc4_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tcr<32, 4, 256, 32>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc_f16(PfAttnP p)
{
    PDL_START();
    pf_attn_tc<0>(p);
}
KERNEL void __launch_bounds__(128) pf_attn_tc_q8(PfAttnP p)
{
    PDL_START();
    pf_attn_tc<32>(p);
}
