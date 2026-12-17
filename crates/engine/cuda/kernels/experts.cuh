// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// The routed experts of a decode pass: router, rotation, gate/up and down kernels over the record formats of the store
// (trellis helpers in trellis.cuh), and the combine with the shared expert.
#pragma once

// ====================================================================================================== MoE
// router: softmax over 256 logits (float), top 8 (ties to the lower index), renormalised -> idx [8], w fp16 [8]
struct RouterP
{
    const half* logits;
    int* idx;
    half* w;
};
__device__ __forceinline__ void warp_argmax(float& v, int& i)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i))
        {
            v = v2;
            i = i2;
        }
    }
}
KERNEL void __launch_bounds__(256) router_topk(RouterP p0)
{
    PDL_START();
    RouterP p = p0; // block = input row (logits rows of 260)
    p.logits += blockIdx.x * 260;
    p.idx += blockIdx.x * 8;
    p.w += blockIdx.x * 8;
    __shared__ float red[33];
    __shared__ float cv[64];
    __shared__ int ci[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float l = __half2float(p.logits[tid]);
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
    // two levels (the same entries in the same order as 8 rounds of a block argmax): each warp's top 8 by shuffles,
    // then warp 0 picks the top 8 of the 64 candidates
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
            p.idx[k] = topi[k];
            p.w[k] = __float2half(topv[k] / sum);
        }
    }
}

// xr = H diag(sign) x / sqrt(2048) (the trellis input rotation of a layer), one block of 256 threads
struct HadP
{
    const half* x;
    const int8_t* sign;
    half* xr;
};
KERNEL void __launch_bounds__(256) had_in(HadP p0)
{
    PDL_START();
    HadP p = p0; // block = input row
    p.x += blockIdx.x * 2048;
    p.xr += blockIdx.x * 2048;
    __shared__ float scratch[2048];
    const int t = threadIdx.x;
    float v[8];
    uint4 packed = *reinterpret_cast<const uint4*>(p.x + t * 8);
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
    *reinterpret_cast<uint4*>(p.xr + t * 8) = result;
}

// Record layout of one expert (gate_up [1024][2048], down [2048][512]) per store format (FP16 or fmt2): byte offsets of
// gate_up values / scales and down values / scales (trellis: f32 row scales, then the int8 input signs).
struct RecLayout
{
    int64_t guv, gus, dnv, dns, end;
};
__device__ __forceinline__ RecLayout rec_layout(int f)
{
    if (tr::isTB(f))
    {
        // fmt2: gate_up words (1024 rows x 16 segments), f32 scales + signs, down words (2048 x 4), scales + signs
        const int64_t gw = tr::tbBits(tr::tbPartCode(f, false)) / 32, dw = tr::tbBits(tr::tbPartCode(f, true)) / 32;
        const int64_t gus = 1024 * 16 * gw * 4, dnv = gus + 1024 * 4 + 2048, dns = dnv + 2048 * 4 * dw * 4;
        return {0, gus, dnv, dns, dns + 2048 * 4 + 512};
    }
    return {0, 4194304, 4194304, 6291456, 6291456}; // kFP16
}

// routed experts, gate + up: gu[k][1024] (float) for the 8 selected experts of one token. Grid (32, 8): 32 rows per
// block, blockIdx.y = routed slot k. Trellis records read the rotated input xr, the others x.
struct ExpAP
{
    const uint64_t* rec; // per expert: device address of its record
    const int* fmt;      // per expert: store format
    const int* idx;      // [8] selected experts
    const half* x;
    const half* xr;
    float* gu;
    // Offload strategy (all null when every record is resident): per routed pair the record to read (a VRAM slot or
    // the pinned host record), the slot to fill while reading it (read-through admission, or 0), and CPU pairs (skipped)
    const uint64_t* src;
    const uint64_t* dst;
    const int* cpu;
};
// Read-through admission: copy rows [r0, r0 + n) of one projection (values, then per-row scales; trellis: FP32 row
// scales followed by the projection's column signs, copied by the first block) from the host record into the slot.
__device__ __forceinline__ void rt_copy(const uint8_t* src, uint8_t* dst, int64_t vbeg, int64_t sbeg, int64_t send, int r0, int n,
    int rows, bool trel, bool first)
{
    const int64_t vb = (sbeg - vbeg) / rows;
    const uint4* vs = reinterpret_cast<const uint4*>(src + vbeg + r0 * vb);
    uint4* vd = reinterpret_cast<uint4*>(dst + vbeg + r0 * vb);
    for (int64_t i = threadIdx.x; i < n * vb / 16; i += blockDim.x)
        vd[i] = vs[i];
    const int64_t sb = trel ? 4 : (send - sbeg) / rows;
    const uint32_t* ss = reinterpret_cast<const uint32_t*>(src + sbeg + r0 * sb);
    uint32_t* sd = reinterpret_cast<uint32_t*>(dst + sbeg + r0 * sb);
    for (int64_t i = threadIdx.x; i < n * sb / 4; i += blockDim.x)
        sd[i] = ss[i];
    if (trel && first)
    {
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(src + sbeg + rows * 4);
        uint32_t* gd = reinterpret_cast<uint32_t*>(dst + sbeg + rows * 4);
        for (int64_t i = threadIdx.x; i < (send - sbeg - rows * 4) / 4; i += blockDim.x)
            gd[i] = gs[i];
    }
}
// Pairs of a multi-row pass (8 per row) that chose the same trellis expert are decoded once: the block of the
// first such pair handles all of them (at most one per row, <= 4), the others exit. Returns the pair count (0: not
// the first).
__device__ __forceinline__ int exp_owner(const int* idx, int k, int np, int e, int (&list)[4])
{
    for (int q = 0; q < k; ++q)
        if (idx[q] == e)
            return 0;
    int n = 0;
    for (int q = k; q < np && n < 4; ++q)
        if (idx[q] == e)
            list[n++] = q;
    return n;
}
constexpr int GU_PSTR = 1040; // half2 per staged gate_up activation (trellisPairPad layout)
constexpr int DN_PSTR = 264;  // half2 per staged down activation
// fmt2 part of rate code c (bits per segment tbBits(c)); 3INST parts (inst: codes <= c_inst3_max) or mul1
template <int NR, int SEG>
__device__ __forceinline__ void exp_rows_tb(int c, bool inst, const uint8_t* v, const float* s, int row0, const half2* x,
    int xstr, int lane, float (&acc)[NR][4])
{
    if (inst)
    {
        switch (c)
        {
        case 0: tr::trellisRowsDotTBFixed<192, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 1: tr::trellisRowsDotTBFixed<256, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 2: tr::trellisRowsDotTBFixed<320, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 3: tr::trellisRowsDotTBFixed<384, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 4: tr::trellisRowsDotTBFixed<448, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 5: tr::trellisRowsDotTBFixed<512, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 6: tr::trellisRowsDotTBFixed<640, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 7: tr::trellisRowsDotTBFixed<768, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 8: tr::trellisRowsDotTBFixed<896, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 9: tr::trellisRowsDotTBFixed<1024, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        case 10: tr::trellisRowsDotTBFixed<128, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        default: tr::trellisRowsDotTBFixed<160, SEG, NR, true>(v, s, row0, x, xstr, lane, acc); break;
        }
        return;
    }
    switch (c)
    {
    case 0: tr::trellisRowsDotTBFixed<192, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 1: tr::trellisRowsDotTBFixed<256, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 2: tr::trellisRowsDotTBFixed<320, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 3: tr::trellisRowsDotTBFixed<384, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 4: tr::trellisRowsDotTBFixed<448, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 5: tr::trellisRowsDotTBFixed<512, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 6: tr::trellisRowsDotTBFixed<640, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 7: tr::trellisRowsDotTBFixed<768, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 8: tr::trellisRowsDotTBFixed<896, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 9: tr::trellisRowsDotTBFixed<1024, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    case 10: tr::trellisRowsDotTBFixed<128, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    default: tr::trellisRowsDotTBFixed<160, SEG, NR>(v, s, row0, x, xstr, lane, acc); break;
    }
}
template <int NR, int SEG, int ROWS>
__device__ __forceinline__ void exp_rows(int f, const uint8_t* v, const void* sc, int row0, const void* xs, int xstr, int cols,
    int lane, const int (&list)[4], float* outf, half* outh)
{
    float acc[NR][4] = {};
    // f: the part format (tr::partFormat)
    if (tr::isTB(f))
        exp_rows_tb<NR, SEG>(tr::tbCode(f), tr::isInstPart(f), v, reinterpret_cast<const float*>(sc), row0, reinterpret_cast<const half2*>(xs), xstr, lane, acc);
    else
    {
        // FP16 rows are bandwidth-bound: the rows one after another (the weights come from L1 / L2 again)
#pragma unroll 1
        for (int n = 0; n < NR; ++n)
        {
            float a1[1][4] = {};
            const float* x = reinterpret_cast<const float*>(xs) + n * xstr;
            tr::rowsDot<tr::kFP16>(v, nullptr, row0, cols, x, 0, lane, a1);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[n][r] = a1[0][r];
        }
    }
    if (lane < 4)
    {
#pragma unroll
        for (int n = 0; n < NR; ++n)
        {
            float x = acc[n][0];
#pragma unroll
            for (int r = 1; r < 4; ++r)
                x = lane == r ? acc[n][r] : x;
            if (outf != nullptr)
                outf[list[n] * ROWS + row0 + lane] = x;
            else
                outh[list[n] * ROWS + row0 + lane] = __float2half(x);
        }
    }
}

template <int MR>
__device__ __forceinline__ void exp_gate_up_t(const ExpAP& p)
{
    PDL_START();
    __shared__ float4 sm4[MR * 2048 / 4];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
    const RecLayout L = rec_layout(f);
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * 32 + warp * 4;
    int list[4] = {k, 0, 0, 0};
    const int nr = MR == 1 ? 1 : exp_owner(p.idx, k, gridDim.y, e, list);
    if (nr == 0)
        return;
    if (p.dst != nullptr && p.dst[k] != 0)
    {
        uint8_t* d = reinterpret_cast<uint8_t*>(p.dst[k]);
        rt_copy(base, d, L.guv, L.gus, L.dnv, blockIdx.x * 32, 32, 1024, trel, blockIdx.x == 0);
        __syncthreads();
        base = d;
    }
    int xstr;
    if (trel)
    {
        half2* pairs = reinterpret_cast<half2*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int q = tid; q < 1024; q += 256)
                pairs[n * GU_PSTR + tr::trellisPairPad(q)] = reinterpret_cast<const half2*>(p.xr + (list[n] >> 3) * 2048)[q];
        xstr = GU_PSTR;
    }
    else
    {
        float* act = reinterpret_cast<float*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int i = tid; i < 2048; i += 256)
                act[n * 2048 + i] = __half2float(p.x[(list[n] >> 3) * 2048 + i]);
        xstr = 2048;
    }
    __syncthreads();
    const uint8_t* v = base + L.guv;
    const void* sc = base + L.gus;
    if (nr == 1)
        exp_rows<1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 2 && nr == 2)
        exp_rows<MR >= 2 ? 2 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 3 && nr == 3)
        exp_rows<MR >= 3 ? 3 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
    else if (MR >= 4)
        exp_rows<MR >= 4 ? 4 : 1, 16, 1024>(tr::partFormat(f, false), v, sc, row0, sm4, xstr, 2048, lane, list, p.gu, nullptr);
}
// MR > 1 (one block per distinct expert of a multi-row pass, decoding it once for all its rows) is slower on Thor
// than one block per (row, expert) pair: the multi-row variants need ~100 registers (occupancy), and consecutive
// tokens share few experts. Verify passes use MR = 1 over 8 R pairs.
KERNEL void __launch_bounds__(256) exp_gate_up(ExpAP p)
{
    exp_gate_up_t<1>(p);
}

// routed experts, activation: a[k][i] = silu(g) u (fp16 roundings as the Metal kExpA epilogue); trellis records
// rotate it (input signs of the down projection, 512-point Hadamard, orthonormal). One block per routed slot.
struct ExpActP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* gu;
    float* act;
    const uint64_t* src;
    const int* cpu;
};
KERNEL void __launch_bounds__(256) exp_act(ExpActP p)
{
    PDL_START();
    __shared__ float a[512];
    const int k = blockIdx.x, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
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
        p.act[k * 512 + i] = a[i] * nrm;
}

// routed experts, down: y[k][2048] = W_down act[k] (exp_act's output). Grid (64, 8), 32 rows per block.
struct ExpBP
{
    const uint64_t* rec;
    const int* fmt;
    const int* idx;
    const float* act;
    half* y;
    const uint64_t* src;
    const uint64_t* dst;
    const int* cpu;
};
template <int MR>
__device__ __forceinline__ void exp_down_t(const ExpBP& p)
{
    PDL_START();
    __shared__ float4 sm4[MR * 512 / 4 + 16];
    const int k = blockIdx.y, e = p.idx[k], f = p.fmt[e];
    if (p.cpu != nullptr && p.cpu[k] != 0)
        return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(p.src != nullptr ? p.src[k] : p.rec[e]);
    const RecLayout L = rec_layout(f);
    const bool trel = tr::isTrellis(f);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * 32 + warp * 4;
    int list[4] = {k, 0, 0, 0};
    const int nr = MR == 1 ? 1 : exp_owner(p.idx, k, gridDim.y, e, list);
    if (nr == 0)
        return;
    if (p.dst != nullptr && p.dst[k] != 0)
    {
        uint8_t* d = reinterpret_cast<uint8_t*>(p.dst[k]);
        rt_copy(base, d, L.dnv, L.dns, L.end, blockIdx.x * 32, 32, 2048, trel, blockIdx.x == 0);
        __syncthreads();
        base = d;
    }
    int xstr;
    if (trel)
    {
        half2* pairs = reinterpret_cast<half2*>(sm4);
        for (int n = 0; n < nr; ++n)
            pairs[n * DN_PSTR + tr::trellisPairPad(tid)]
                = __floats2half2_rn(p.act[list[n] * 512 + 2 * tid], p.act[list[n] * 512 + 2 * tid + 1]);
        xstr = DN_PSTR;
    }
    else
    {
        float* a = reinterpret_cast<float*>(sm4);
        for (int n = 0; n < nr; ++n)
            for (int i = tid; i < 512; i += 256)
                a[n * 512 + i] = p.act[list[n] * 512 + i];
        xstr = 512;
    }
    __syncthreads();
    const uint8_t* v = base + L.dnv;
    const void* sc = base + L.dns;
    if (nr == 1)
        exp_rows<1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 2 && nr == 2)
        exp_rows<MR >= 2 ? 2 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 3 && nr == 3)
        exp_rows<MR >= 3 ? 3 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
    else if (MR >= 4)
        exp_rows<MR >= 4 ? 4 : 1, 4, 2048>(tr::partFormat(f, true), v, sc, row0, sm4, xstr, 512, lane, list, nullptr, p.y);
}
KERNEL void __launch_bounds__(256) exp_down(ExpBP p)
{
    exp_down_t<1>(p);
}

// The codebook value of every 16-bit state (tests): out[s] = mul1, or 3INST when inst.
struct TbCodebookP
{
    half* out;
    int inst;
    int code; // inst: the rate code whose constants (c_inst3) are used
};
KERNEL void __launch_bounds__(256) tb_codebook(TbCodebookP p)
{
    const uint32_t s = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (s >= 65536)
        return;
    reinterpret_cast<half2*>(p.out)[s / 2] = p.inst ? tr::instPairK(s, s + 1, c_inst3[p.code % tr::kTB_CODES]) : tr::mul1Pair(s, s + 1);
}

// end of the MoE block: acc = sum_k fp16(y[k] w[k]) (fp16, k order), z = acc + fp16(sg sh), hx[s H + r] += fp16(z inj[s])
struct CombineP
{
    const half* y;
    const half* w;
    const half* sh;
    const half* sg;
    const half* inj;
    half* hx;
    // Offload: CPU-computed pairs (rows of cpuOut, host-mapped) and the CPU job counters (wait until done >= expected)
    const int* cpu;
    const half* cpuOut;
    const int* done;
    const int* expected;
};
KERNEL void __launch_bounds__(256) moe_combine(CombineP p0)
{
    PDL_START();
    CombineP p = p0; // blockIdx.y = row
    {
        const int q = blockIdx.y;
        p.y += q * 8 * 2048;
        p.w += q * 8;
        p.sh += q * 2048;
        p.sg += q * 260;
        p.inj += q * 4;
        p.hx += q * 4 * 2048;
    }
    __shared__ int oncpu[8];
    if (p.cpu != nullptr)
    {
        const int q = blockIdx.y;
        if (threadIdx.x < 8)
            oncpu[threadIdx.x] = p.cpu[q * 8 + threadIdx.x];
        __syncthreads();
        bool any = false;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            any |= oncpu[k] != 0;
        if (any && threadIdx.x == 0)
        {
            const int target = *reinterpret_cast<const volatile int*>(p.expected);
            while (*reinterpret_cast<const volatile int*>(p.done) < target)
                __nanosleep(256);
            __threadfence_system();
        }
        __syncthreads();
    }
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= 2048)
        return;
    half acc = __float2half(0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        half yv = p.y[k * 2048 + r];
        if (p.cpu != nullptr && oncpu[k] != 0)
            yv = __ushort_as_half(reinterpret_cast<const volatile unsigned short*>(p.cpuOut)[(size_t)(blockIdx.y * 8 + k) * 2048 + r]);
        half pr = __hmul(yv, p.w[k]);
        acc = __hadd(pr, acc);
    }
    half ps = __hmul(p.sg[0], p.sh[r]);
    half z = __hadd(acc, ps);
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        half pr = __hmul(z, p.inj[s]);
        p.hx[s * 2048 + r] = __hadd(p.hx[s * 2048 + r], pr);
    }
}
