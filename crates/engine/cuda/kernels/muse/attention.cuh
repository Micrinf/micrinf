// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Attention of the Muse layers and of the DFlash2 draft's block pass: q / k preparation and the KV write (bf16 rings for the
// sliding layers, INT8 rows with one fp16 scale for the global ones), the tensor-core GQA attention (flash-decoding runs of
// keys, fp16 products, fp32 sums), the prefill attention with K/V tiles shared by 4 rows, the join of the runs with the
// output gate, and the commit of a tree's kept rows. Ports of the Metal engine's kernels/muse_ops.metal attention.
#pragma once

struct AttnArgs {
    int heads, kv_heads, slots, window, int8, block;
    float scale, eps, qscale, theta;
    const int* tree;
};
__device__ __forceinline__ AttnArgs attn_args(const MuseAttnP& p) {
    AttnArgs a;
    a.heads = p.heads; a.kv_heads = p.kv_heads; a.slots = p.slots; a.window = p.window; a.int8 = p.int8; a.block = p.block;
    a.scale = p.scale; a.eps = p.eps; a.qscale = p.qscale; a.theta = p.theta; a.tree = p.tree;
    return a;
}
__device__ __forceinline__ int row_position(const AttnArgs& a, int P, int tok) { return a.tree ? P + a.tree[tok * TREE_W] : P + tok; }
__device__ __forceinline__ int key_place(const AttnArgs& a, int P, int tok, int t) { return (a.tree && t >= P) ? P + a.tree[tok * TREE_W + 1 + (t - P)] : t; }

// a row of 128 values (thread t holds value t) as INT8: scale = fp16(max(amax / 127, 2^-24)), codes rtne(x / scale)
__device__ __forceinline__ void quant_row8(float x, float* amx, int8_t* codes, __half* sc) {
    const int t = threadIdx.x;
    float am = fabsf(x);
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((t & 31) == 0) amx[t >> 5] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(amx[0], amx[1]), fmaxf(amx[2], amx[3]));
    __syncthreads();
    const __half s = __float2half_rn(fmaxf(amax / 127.0f, 5.9604645e-8f));
    codes[t] = (int8_t)fminf(fmaxf(rintf(x / __half2float(s)), -127.0f), 127.0f);
    if (t == 0) *sc = s;
}

// tree verify commit: the kept rows' K/V of every layer (row moves[j] -> j for j = 1 .. moves[0] - 1, in this order: a
// kept row never sits below its depth, so no move overwrites a later one's source). Grid (layers, kv heads), 128 threads.
__device__ __forceinline__ void tree_commit(const MuseRowsP& p) {
    const MuseKvLayer K = p.layers[blockIdx.x];
    const int* __restrict__ moves = p.moves;
    const int* __restrict__ dpos = p.dpos;
    const int kvh = blockIdx.y, t = threadIdx.x, n = moves[0], P = *dpos;
    for (int j = 1; j < n; j++) {
        const int src = moves[j];
        if (src != j) {
            const size_t si = (size_t)kvh * K.slots + (P + src) % K.slots, di = (size_t)kvh * K.slots + (P + j) % K.slots;
            if (K.int8) {
                ((int8_t*)K.k)[di * HDIM + t] = ((const int8_t*)K.k)[si * HDIM + t];
                ((int8_t*)K.v)[di * HDIM + t] = ((const int8_t*)K.v)[si * HDIM + t];
                if (t == 0) { K.ks[di] = K.ks[si]; K.vs[di] = K.vs[si]; }
            } else {
                ((bf16*)K.k)[di * HDIM + t] = ((const bf16*)K.k)[si * HDIM + t];
                ((bf16*)K.v)[di * HDIM + t] = ((const bf16*)K.v)[si * HDIM + t];
            }
        }
        __syncthreads();
    }
}
// the kept rows of a row-major matrix [rows][width] (feature rows), the same moves; each thread owns its columns
__device__ __forceinline__ void rows_keep(const MuseRowsP& p) {
    bf16* __restrict__ x = p.x;
    const int width = p.width;
    const int* __restrict__ moves = p.moves;
    const int c = blockIdx.x * blockDim.x + threadIdx.x, n = moves[0];
    if (c >= width) return;
    for (int j = 1; j < n; j++) {
        const int src = moves[j];
        if (src != j) x[(size_t)j * width + c] = x[(size_t)src * width + c];
    }
}

// q / k: weight-less RMS norm over head_dim, q * qk_scale, rope when theta > 0; k, v to the cache at slot pos % slots.
// Grid (rows, heads + kv_heads), 128 threads.
__device__ __forceinline__ void attention_prepare(const MuseAttnP& p) {
    const AttnArgs a = attn_args(p);
    bf16* __restrict__ q = p.q;
    const bf16* __restrict__ k = p.k;
    const bf16* __restrict__ v = p.v;
    void* kc = p.kc;
    void* vc = p.vc;
    __half* ks = p.ks;
    __half* vs = p.vs;
    const int* __restrict__ dpos = p.dpos;
    __shared__ float tmp[4], amx[4], row[HDIM];
    const int tok = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool isq = head < a.heads;
    const int kvh = head - a.heads;
    const int pos = row_position(a, *dpos, tok), at = (*dpos + tok) % a.slots;
    const size_t item = (size_t)kvh * a.slots + at;
    if (!isq) {
        const bf16 vv = v[(tok * a.kv_heads + kvh) * HDIM + t];
        if (a.int8) quant_row8(__bfloat162float(vv), amx, (int8_t*)vc + item * HDIM, vs + item);
        else ((bf16*)vc)[item * HDIM + t] = vv;
    }
    const float x = __bfloat162float(isq ? q[(tok * a.heads + head) * HDIM + t] : k[(tok * a.kv_heads + kvh) * HDIM + t]);
    float s = x * x;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((t & 31) == 0) tmp[t >> 5] = s;
    __syncthreads();
    const float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    float y = x / sqrtf(ss / (float)HDIM + a.eps);
    y = bfr(y);
    if (isq) y = bfr(y * a.qscale);
    if (a.theta > 0.0f) {
        row[t] = y;
        __syncthreads();
        const int i = t % 64;
        const float ang = (float)pos * powf(a.theta, -(float)i / 64.0f);
        float sn, c;
        sincosf(ang, &sn, &c);
        const float lo = row[i], hi = row[i + 64];
        y = t < 64 ? lo * c - hi * sn : hi * c + lo * sn;
    }
    if (isq) q[(tok * a.heads + head) * HDIM + t] = __float2bfloat16_rn(y);
    else if (a.int8) quant_row8(bfr(y), amx, (int8_t*)kc + item * HDIM, ks + item);
    else ((bf16*)kc)[item * HDIM + t] = __float2bfloat16_rn(y);
}

// joins the runs, applies the output gate: out = bf16(att) * sigmoid(gate) (no gate: the draft). Grid (rows, heads), 128.
__device__ __forceinline__ void attention_merge(const MuseAttnP& p) {
    const float* __restrict__ part = p.part;
    const bf16* __restrict__ gate = p.gate;
    bf16* __restrict__ out = p.out;
    const int heads = p.heads, splits = p.splits;
    const int tok = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const float* src = part + ((size_t)tok * heads + head) * splits * (HDIM + 2);
    float mm = -INFINITY;
    for (int s = 0; s < splits; s++) mm = fmaxf(mm, src[s * (HDIM + 2)]);
    float ll = 0.0f, o = 0.0f;
    for (int s = 0; s < splits; s++) {
        const float ms = src[s * (HDIM + 2)];
        const float c = ms == -INFINITY ? 0.0f : __expf(ms - mm);
        ll += src[s * (HDIM + 2) + 1] * c;
        o += src[s * (HDIM + 2) + 2 + t] * c;
    }
    const size_t idx = ((size_t)tok * heads + head) * HDIM + t;
    const float att = bfr(o / ll);
    out[idx] = gate ? __float2bfloat16_rn(att / (1.0f + __expf(-__bfloat162float(gate[idx])))) : __float2bfloat16_rn(att);
}

// ---- tensor-core GQA attention (flash-decoding style). One block per (row, KV head, run of keys), 4 warps; each warp
// takes every 4th tile of 32 keys: S = Q K^T with mma.m16n8k16 (the 16 query heads of the KV head are the 16 rows, fp16
// inputs, fp32 sums), an online softmax per head in registers, O += P V with P in fp16 (FlashAttention-2 layout: the S
// fragments of two key tiles are the A fragment of P). The 4 warps are joined in shared memory; the block writes one
// partial ([row][head][split][2 + 128]) for attention_merge.
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// key `key`, dims d, d + 1 of the cache as fp16 pair (bf16 rows, or INT8 codes times the row's fp16 scale, rounded to
// bf16 as the old kernel did)
__device__ __forceinline__ uint32_t kv_pair(const void* base, const __half* sc, size_t item, int d, int int8) {
    if (!int8) {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>((const bf16*)base + item * HDIM + d);
        return pack_h2(__low2float(v), __high2float(v));
    }
    const char2 c = *reinterpret_cast<const char2*>((const int8_t*)base + item * HDIM + d);
    const float r = __half2float(sc[item]);
    return pack_h2(bfr(c.x * r), bfr(c.y * r));
}
// G query heads per kv head: the 16 MMA rows are 16 / G rows x G heads (G = 16: one row, the target; G = 4: the DFlash2
// draft's block, 4 rows per block). Every row keeps its own key bounds (masked), the block's runs cover their union.
template <int G>
__device__ __forceinline__ void attention_tensor(const MuseAttnP& p) {
    const AttnArgs a = attn_args(p);
    const bf16* __restrict__ q = p.q;
    const void* kc = p.kc;
    const void* vc = p.vc;
    const __half* ks = p.ks;
    const __half* vs = p.vs;
    float* __restrict__ part = p.part;
    const int* __restrict__ dpos = p.dpos;
    const int splits = p.splits, rows = p.rows;
    constexpr int TK = 32, TPB = 16 / G;
    __shared__ __align__(16) __half vt[4][TK][HDIM + 8];   // per warp: the V tile (row = key); also the join's floats
    __shared__ float om[4][16], ol[4][16];  // per warp, the 16 MMA rows
    const int tok = blockIdx.x * TPB, kvh = blockIdx.y, sp = blockIdx.z;
    const size_t kvb = (size_t)kvh * a.slots;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3;
    auto lo_of = [&](int t) { const int ps = row_position(a, *dpos, t); return (a.window != 0 && ps + 1 > a.window) ? ps + 1 - a.window : 0; };
    auto hi_of = [&](int t) { return a.block ? *dpos + rows - 1 : row_position(a, *dpos, t); };
    const int tl = min(tok + TPB, rows) - 1;  // the block's last valid token
    const int lo = lo_of(tok), hi = hi_of(tl);
    const int per = (hi + 1 - lo + splits - 1) / splits;
    const int from = lo + sp * per, to = min(hi + 1, from + per);
    // rows gq and gq + 8: token, head and key bounds
    const int t0 = tok + gq / G, t1 = tok + (gq + 8) / G, h0 = gq % G, h1 = (gq + 8) % G;
    const int lo0 = lo_of(min(t0, tl)), hi0 = hi_of(min(t0, tl)), lo1 = lo_of(min(t1, tl)), hi1 = hi_of(min(t1, tl));
    // Q fragments: rows = heads kvh*16 + (gq, gq + 8), 8 k-steps of 16 dims
    uint32_t qa[8][4];
    {
        const bf16* q0 = q + ((size_t)min(t0, tl) * a.heads + kvh * G + h0) * HDIM;
        const bf16* q1 = q + ((size_t)min(t1, tl) * a.heads + kvh * G + h1) * HDIM;
#pragma unroll
        for (int ks_ = 0; ks_ < 8; ks_++) {
            const int d = ks_ * 16 + tig * 2;
            qa[ks_][0] = pack_h2(__bfloat162float(q0[d]), __bfloat162float(q0[d + 1]));
            qa[ks_][1] = pack_h2(__bfloat162float(q1[d]), __bfloat162float(q1[d + 1]));
            qa[ks_][2] = pack_h2(__bfloat162float(q0[d + 8]), __bfloat162float(q0[d + 9]));
            qa[ks_][3] = pack_h2(__bfloat162float(q1[d + 8]), __bfloat162float(q1[d + 9]));
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;  // heads gq, gq + 8
    for (int k0 = from + warp * TK; k0 < to; k0 += 4 * TK) {
        const int nk = min(TK, to - k0);
        // S = Q K^T: 4 tiles of 8 keys
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            const int key = j * 8 + gq;
            const size_t item = kvb + key_place(a, *dpos, tok, k0 + min(key, nk - 1)) % a.slots;
#pragma unroll
            for (int ks_ = 0; ks_ < 8; ks_++) {
                const int d = ks_ * 16 + tig * 2;
                mma_f16(sc[j], qa[ks_], kv_pair(kc, ks, item, d, a.int8), kv_pair(kc, ks, item, d + 8, a.int8));
            }
        }
        // V tile to shared memory (row = key); lane L loads dims 4L .. 4L + 3 of every key
        for (int key = 0; key < TK; key++) {
            const size_t item = kvb + key_place(a, *dpos, tok, k0 + min(key, nk - 1)) % a.slots;
            const uint32_t p0 = kv_pair(vc, vs, item, lane * 4, a.int8), p1 = kv_pair(vc, vs, item, lane * 4 + 2, a.int8);
            *reinterpret_cast<uint2*>(&vt[warp][key][lane * 4]) = make_uint2(p0, p1);
        }
        // scale, mask, online softmax (rows gq: c0 c1, gq + 8: c2 c3; a row's 32 keys are spread over the 4 lanes of tig)
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = j * 8 + tig * 2 + (e & 1);
                const bool in = TPB == 1 || (e < 2 ? (k0 + key >= lo0 && k0 + key <= hi0) : (k0 + key >= lo1 && k0 + key <= hi1));
                sc[j][e] = key < nk && in ? sc[j][e] * a.scale : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, sc[j][e]); else mx1 = fmaxf(mx1, sc[j][e]);
            }
        for (int o_ = 1; o_ <= 2; o_ <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_)); }
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float c0 = m0 == -INFINITY ? 0.0f : __expf(m0 - n0), c1 = m1 == -INFINITY ? 0.0f : __expf(m1 - n1);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float p = sc[j][e] == -INFINITY ? 0.0f : __expf(sc[j][e] - (e < 2 ? n0 : n1));
                sc[j][e] = p;
                if (e < 2) s0 += p; else s1 += p;
            }
        for (int o_ = 1; o_ <= 2; o_ <<= 1) { s0 += __shfl_xor_sync(0xffffffffu, s0, o_); s1 += __shfl_xor_sync(0xffffffffu, s1, o_); }
        l0 = l0 * c0 + s0; l1 = l1 * c1 + s1; m0 = n0; m1 = n1;
#pragma unroll
        for (int i = 0; i < 16; i++) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        __syncwarp();
        // O += P V: P as A fragments (2 k-steps of 16 keys), V^T fragments from the shared tile
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            const uint32_t pa[4] = {pack_h2(sc[2 * kk][0], sc[2 * kk][1]), pack_h2(sc[2 * kk][2], sc[2 * kk][3]),
                                    pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
            const int kb = kk * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int dim = nt * 8 + gq;
                __half2 b0 = __halves2half2(vt[warp][kb][dim], vt[warp][kb + 1][dim]);
                __half2 b1 = __halves2half2(vt[warp][kb + 8][dim], vt[warp][kb + 9][dim]);
                mma_f16(o[nt], pa, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
            }
        }
        __syncwarp();
    }
    // join the 4 warps: each writes its rescale-free state (m, l, O) to shared memory (the V tiles' space), then every
    // thread joins 16 (head, dim) outputs
    __syncthreads();
    float* ow = reinterpret_cast<float*>(&vt[0][0][0]);  // [4][16][128] floats = 32 KiB (vt holds 34 KiB)
    if (tig == 0) { om[warp][gq] = m0; om[warp][gq + 8] = m1; ol[warp][gq] = l0; ol[warp][gq + 8] = l1; }
#pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        const int dim = nt * 8 + tig * 2;
        ow[(warp * 16 + gq) * HDIM + dim] = o[nt][0]; ow[(warp * 16 + gq) * HDIM + dim + 1] = o[nt][1];
        ow[(warp * 16 + gq + 8) * HDIM + dim] = o[nt][2]; ow[(warp * 16 + gq + 8) * HDIM + dim + 1] = o[nt][3];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * HDIM; i += 128) {
        const int hh = i / HDIM, d = i % HDIM;
        float mm = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; w++) mm = fmaxf(mm, om[w][hh]);
        float ll = 0.0f, acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const float f = om[w][hh] == -INFINITY ? 0.0f : __expf(om[w][hh] - mm);
            ll += ol[w][hh] * f;
            acc += ow[(w * 16 + hh) * HDIM + d] * f;
        }
        const int tr = tok + hh / G;
        if (tr >= rows) continue;
        float* dst = part + (((size_t)tr * a.heads + kvh * G + hh % G) * splits + sp) * (HDIM + 2);
        if (d == 0) { dst[0] = mm; dst[1] = ll; }
        dst[2 + d] = acc;
    }
}

// prefill passes (more than 16 rows; not a tree pass): 4 rows per block, a warp each (its 16 heads), share the K/V tiles
// converted once into shared memory. Key runs: `splits` equal parts of the block's keys, 32-key tiles in order inside a run,
// one online softmax per row. Rows t0 .. t0 + rows - 1 of the pass (a launch of a part of them: the partials fit the
// buffer); a block's runs depend only on its 4 rows, so the result does not depend on how the pass is cut into launches.
__device__ __forceinline__ void attention_prefill(const MuseAttnP& p) {
    const AttnArgs a = attn_args(p);
    const bf16* __restrict__ q = p.q;
    const void* kc = p.kc;
    const void* vc = p.vc;
    const __half* ks = p.ks;
    const __half* vs = p.vs;
    float* __restrict__ part = p.part;
    const int* __restrict__ dpos = p.dpos;
    const int t0 = p.t0, rows = p.rows, splits = p.splits;
    constexpr int TK = 32, LD = HDIM + 8;
    __shared__ __align__(16) __half kt[TK][LD];
    __shared__ __align__(16) __half vt[TK][LD];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tig = lane & 3;
    const int kvh = blockIdx.y, tok0 = blockIdx.x * 4;
    const int tlast = min(tok0 + 4, rows) - 1;
    const int tok = min(tok0 + warp, tlast);
    const bool valid = tok0 + warp < rows;
    const int P = *dpos + t0;  // (positions of this launch's tokens: P + tok)
    auto lo_of = [&](int t) { const int ps = P + t; return (a.window != 0 && ps + 1 > a.window) ? ps + 1 - a.window : 0; };
    const int lo_t = lo_of(tok), hi_t = P + tok;
    const int blo = lo_of(tok0), bhi = P + tlast;
    const size_t kvb = (size_t)kvh * a.slots;
    uint32_t qa[8][4];
    {
        const bf16* q0 = q + ((size_t)tok * a.heads + kvh * 16 + gq) * HDIM;
        const bf16* q1 = q0 + 8 * HDIM;
#pragma unroll
        for (int ks_ = 0; ks_ < 8; ks_++) {
            const int d = ks_ * 16 + tig * 2;
            qa[ks_][0] = pack_h2(__bfloat162float(q0[d]), __bfloat162float(q0[d + 1]));
            qa[ks_][1] = pack_h2(__bfloat162float(q1[d]), __bfloat162float(q1[d + 1]));
            qa[ks_][2] = pack_h2(__bfloat162float(q0[d + 8]), __bfloat162float(q0[d + 9]));
            qa[ks_][3] = pack_h2(__bfloat162float(q1[d + 8]), __bfloat162float(q1[d + 9]));
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int per = ((bhi + 1 - blo + splits - 1) / splits + TK - 1) / TK * TK;
    const int kfrom = blo + blockIdx.z * per, kto = min(bhi + 1, kfrom + per);
    for (int k0 = kfrom; k0 < kto; k0 += TK) {
        const int nk = min(TK, kto - k0);
        __syncthreads();
        // stage: thread t converts 8 consecutive dims of key t / 16 (K and V), 4 passes of 8 keys
        for (int e = threadIdx.x; e < TK * (HDIM / 8); e += 128) {
            const int key = e / (HDIM / 8), d8 = (e % (HDIM / 8)) * 8;
            const size_t item = kvb + (size_t)((k0 + min(key, nk - 1)) % a.slots);
            uint32_t pk[4], pv[4];
#pragma unroll
            for (int j = 0; j < 4; j++) { pk[j] = kv_pair(kc, ks, item, d8 + 2 * j, a.int8); pv[j] = kv_pair(vc, vs, item, d8 + 2 * j, a.int8); }
            *reinterpret_cast<uint4*>(&kt[key][d8]) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            *reinterpret_cast<uint4*>(&vt[key][d8]) = make_uint4(pv[0], pv[1], pv[2], pv[3]);
        }
        __syncthreads();
        if (k0 > hi_t || k0 + nk <= lo_t) continue;  // (whole tile outside this warp's token: skip)
        float sc[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            const int key = j * 8 + gq;
#pragma unroll
            for (int ks_ = 0; ks_ < 8; ks_++) {
                const int d = ks_ * 16 + tig * 2;
                mma_f16(sc[j], qa[ks_], *reinterpret_cast<const uint32_t*>(&kt[key][d]), *reinterpret_cast<const uint32_t*>(&kt[key][d + 8]));
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = j * 8 + tig * 2 + (e & 1);
                const bool in = key < nk && k0 + key >= lo_t && k0 + key <= hi_t;
                sc[j][e] = in ? sc[j][e] * a.scale : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, sc[j][e]); else mx1 = fmaxf(mx1, sc[j][e]);
            }
        for (int o_ = 1; o_ <= 2; o_ <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_)); }
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float c0 = m0 == -INFINITY ? 0.0f : __expf(m0 - n0), c1 = m1 == -INFINITY ? 0.0f : __expf(m1 - n1);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float p = sc[j][e] == -INFINITY ? 0.0f : __expf(sc[j][e] - (e < 2 ? n0 : n1));
                sc[j][e] = p;
                if (e < 2) s0 += p; else s1 += p;
            }
        for (int o_ = 1; o_ <= 2; o_ <<= 1) { s0 += __shfl_xor_sync(0xffffffffu, s0, o_); s1 += __shfl_xor_sync(0xffffffffu, s1, o_); }
        l0 = l0 * c0 + s0; l1 = l1 * c1 + s1; m0 = n0; m1 = n1;
#pragma unroll
        for (int i = 0; i < 16; i++) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            const uint32_t pa[4] = {pack_h2(sc[2 * kk][0], sc[2 * kk][1]), pack_h2(sc[2 * kk][2], sc[2 * kk][3]),
                                    pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]), pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
            const int kb = kk * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const int dim = nt * 8 + gq;
                __half2 b0 = __halves2half2(vt[kb][dim], vt[kb + 1][dim]);
                __half2 b1 = __halves2half2(vt[kb + 8][dim], vt[kb + 9][dim]);
                mma_f16(o[nt], pa, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
            }
        }
    }
    if (!valid) return;
    // one split: (m, l, unnormalised O) per row for k_attn_merge
    float* d0 = part + (((size_t)tok * a.heads + kvh * 16 + gq) * splits + blockIdx.z) * (HDIM + 2);
    float* d1 = part + (((size_t)tok * a.heads + kvh * 16 + gq + 8) * splits + blockIdx.z) * (HDIM + 2);
    if (tig == 0) { d0[0] = m0; d0[1] = l0; d1[0] = m1; d1[1] = l1; }
#pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        const int dim = nt * 8 + tig * 2;
        d0[2 + dim] = o[nt][0]; d0[2 + dim + 1] = o[nt][1];
        d1[2 + dim] = o[nt][2]; d1[2 + dim + 1] = o[nt][3];
    }
}

