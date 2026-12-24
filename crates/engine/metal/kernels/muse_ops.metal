// Muse Glimmer 1.5 kernels: embedding, norms, q/k preparation with the KV cache write, attention, activation.
#include <metal_stdlib>
using namespace metal;

struct Dims {
    uint m;
    uint n;
    uint k;
    uint pad;
};
struct AttnDims {
    uint tokens;     // query rows in this call
    uint pos0;       // position of the first query row
    uint window;     // sliding window (0: global, no window)
    uint slots;      // cache slots per head: ring size of a sliding layer, capacity of a global one
    uint heads;      // query heads
    uint kv_heads;
    float scale;     // 1 / sqrt(head_dim)
    float eps;       // rms_norm_eps of the q / k norm
    float qscale;    // qk_scale_factor
    float theta;     // rope theta (0: no rope)
    uint flags;      // 1: the rows of this call see each other (block of the draft), 2: no output gate, 8: INT8 KV rows (a row of
                     // 128 signed bytes and one fp16 scale in kscale / vscale),
                     // 16: the rows are a tree of drafts (see TreeRow)
};

constant constexpr uint HD = 128;

// KV rows of the global layers (flags & 8): INT8, 128 signed bytes and one fp16 scale per (head, slot) in `sc`.
inline float4 kv4(device const bfloat* base, device const half* sc, uint kvh, uint slots, uint slot, uint lane,
                  uint flags) {
    const ulong item = (ulong)kvh * slots + slot;
    if ((flags & 8) == 0) return float4(*((device const bfloat4*)(base + item * HD + lane * 4)));
    const char4 c = *((device const char4*)((device const char*)base + item * HD + lane * 4));
    const float r = float(sc[item]);
    return float4(float(bfloat(float(c.x) * r)), float(bfloat(float(c.y) * r)), float(bfloat(float(c.z) * r)),
                  float(bfloat(float(c.w) * r)));
}

// The row of 128 values (thread t holds value t, 4 simdgroups) as INT8: scale = fp16(max(amax / 127, 2^-24)),
// q = rtne(x / scale) clamped to +-127. `amx`: 4 floats of threadgroup memory.
inline void quant_row8(float x, uint t, uint sg, uint lane, threadgroup float* amx, device char* codes, device half* sc) {
    const float am = simd_max(fabs(x));
    if (lane == 0) amx[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = max(max(amx[0], amx[1]), max(amx[2], amx[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const half s = half(max(amax / 127.0f, 5.9604645e-8f));
    codes[t] = char(clamp(rint(x / float(s)), -127.0f, 127.0f));
    if (t == 0) sc[0] = s;
}

// sum over the threadgroup of 256 threads
inline float tg_sum(float v, threadgroup float* tmp, uint t, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < 8; i++) s += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// y = x * rsqrt(mean(x^2) + eps) * w   (w already holds 1 + weight for the centered norms), one threadgroup per row
kernel void muse_rms_norm(
    device const bfloat* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Dims& d [[buffer(3)]],  // k = width
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    float ss = 0.0f;
    for (uint c = t; c < d.k; c += 256) {
        const float v = float(x[row * d.k + c]);
        ss += v * v;
    }
    const float inv = 1.0f / sqrt(tg_sum(ss, tmp, t, sg, lane) / float(d.k) + eps);
    for (uint c = t; c < d.k; c += 256) out[row * d.k + c] = bfloat(float(x[row * d.k + c]) * inv * w[c]);
}

// h = h + bf16(norm(a)): the post-attention / post-feed-forward norm and the residual add
kernel void muse_norm_add(
    device const bfloat* a [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device bfloat* h [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    float ss = 0.0f;
    for (uint c = t; c < d.k; c += 256) {
        const float v = float(a[row * d.k + c]);
        ss += v * v;
    }
    const float inv = 1.0f / sqrt(tg_sum(ss, tmp, t, sg, lane) / float(d.k) + eps);
    for (uint c = t; c < d.k; c += 256) {
        const float n = float(bfloat(float(a[row * d.k + c]) * inv * w[c]));
        h[row * d.k + c] = bfloat(float(h[row * d.k + c]) + n);
    }
}

// act = silu(gate) * up
kernel void muse_silu_mul(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float a = float(g[i]);
    out[i] = bfloat(float(bfloat(a / (1.0f + exp(-a)))) * float(u[i]));
}

// q / k: weight-less RMS norm over head_dim, q * qk_scale_factor, rope (rotate_half) when theta > 0; k and v are
// written to the cache (slot = (pos0 + row) % slots). Rows of a tree of drafts (flag 16) have positions of their own. Grid: (tokens, heads + kv_heads), 128 threads each.
kernel void muse_qk_prepare(
    device bfloat* q [[buffer(0)]],        // [tokens][heads][128] in place
    device const bfloat* k [[buffer(1)]],  // [tokens][kv_heads][128]
    device const bfloat* v [[buffer(2)]],
    device bfloat* kcache [[buffer(3)]],   // [kv_heads][slots][128]
    device bfloat* vcache [[buffer(4)]],
    constant AttnDims& a [[buffer(5)]],
    device half* kscale [[buffer(6)]],
    device half* koff [[buffer(7)]],
    device half* vscale [[buffer(8)]],
    device half* voff [[buffer(9)]],
    device const uint2* tree [[buffer(10)]],  // (position, rows it sees) per row, read with flag 16
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4];
    threadgroup float amx[4];
    threadgroup float row[HD];
    const uint tok = tg.x, head = tg.y;
    const bool isq = head < a.heads;
    const uint kvh = head - a.heads;
    const uint pos = a.flags & 16 ? tree[tok].x : a.pos0 + tok, at = (a.pos0 + tok) % a.slots;
    if (!isq) {
        // v: plain copy to the cache
        const ulong item = (ulong)kvh * a.slots + at;
        if (a.flags & 8) {
            quant_row8(float(v[(tok * a.kv_heads + kvh) * HD + t]), t, sg, lane, amx, (device char*)vcache + item * HD,
                       vscale + item);
        } else {
            vcache[item * HD + t] = v[(tok * a.kv_heads + kvh) * HD + t];
        }
    }
    float x = float(isq ? q[(tok * a.heads + head) * HD + t] : k[(tok * a.kv_heads + kvh) * HD + t]);
    float s = simd_sum(x * x);
    if (lane == 0) tmp[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    float y = x / sqrt(ss / float(HD) + a.eps);
    y = float(bfloat(y));
    if (isq) y = float(bfloat(y * a.qscale));
    if (a.theta > 0.0f) {
        row[t] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i = t % 64;
        const float ang = float(pos) * pow(a.theta, -float(i) / 64.0f);
        const float c = cos(ang), sn = sin(ang);
        const float lo = row[i], hi = row[i + 64];
        y = t < 64 ? lo * c - hi * sn : hi * c + lo * sn;
    }
    if (isq) {
        q[(tok * a.heads + head) * HD + t] = bfloat(y);
    } else {
        const ulong item = (ulong)kvh * a.slots + at;
        if (a.flags & 8) {
            quant_row8(float(bfloat(y)), t, sg, lane, amx, (device char*)kcache + item * HD, kscale + item);
        } else {
            kcache[item * HD + t] = bfloat(y);
        }
    }
}

// Attention: one threadgroup of 128 threads (4 simdgroups) per (query row, head); simdgroup s takes keys s, s+4, ...;
// a lane holds 4 of the 128 dimensions. Online softmax per simdgroup, merged at the end. Output * sigmoid(gate).
kernel void muse_attention(
    device const bfloat* q [[buffer(0)]],       // [tokens][heads][128]
    device const bfloat* kcache [[buffer(1)]],  // [kv_heads][slots][128]
    device const bfloat* vcache [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],    // [tokens][heads * 128] (pre-sigmoid)
    device bfloat* out [[buffer(4)]],           // [tokens][heads * 128]
    constant AttnDims& a [[buffer(5)]],
    device const half* kscale [[buffer(6)]],
    device const half* koff [[buffer(7)]],
    device const half* vscale [[buffer(8)]],
    device const half* voff [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float mS[4], lS[4];
    threadgroup float accS[4][HD];
    const uint tok = tg.x, head = tg.y;
    const uint kvh = head / (a.heads / a.kv_heads);
    const uint pos = a.pos0 + tok;
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    float qv[4];
    for (int i = 0; i < 4; i++) qv[i] = float(q[(tok * a.heads + head) * HD + lane * 4 + i]);
    float m = -INFINITY, l = 0.0f, acc[4] = {0, 0, 0, 0};
    const uint quant = a.flags;
    const uint hi = (a.flags & 1) ? a.pos0 + a.tokens - 1 : pos;
    for (uint j = lo + sg; j <= hi; j += 4) {
        const uint slot = j % a.slots;
        float s = 0.0f;
        const float4 kk = kv4(kcache, kscale, kvh, a.slots, slot, lane, quant);
        for (int i = 0; i < 4; i++) s += qv[i] * kk[i];
        s = simd_sum(s) * a.scale;
        const float mn = max(m, s);
        const float c = exp(m - mn), p = exp(s - mn);
        l = l * c + p;
        const float4 vv = kv4(vcache, vscale, kvh, a.slots, slot, lane, quant);
        for (int i = 0; i < 4; i++) acc[i] = acc[i] * c + p * vv[i];
        m = mn;
    }
    if (lane == 0) {
        mS[sg] = m;
        lS[sg] = l;
    }
    for (int i = 0; i < 4; i++) accS[sg][lane * 4 + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float mm = max(max(mS[0], mS[1]), max(mS[2], mS[3]));
        float ll = 0.0f, o[4] = {0, 0, 0, 0};
        for (int s2 = 0; s2 < 4; s2++) {
            const float c = mS[s2] == -INFINITY ? 0.0f : exp(mS[s2] - mm);
            ll += lS[s2] * c;
            for (int i = 0; i < 4; i++) o[i] += accS[s2][lane * 4 + i] * c;
        }
        for (int i = 0; i < 4; i++) {
            const uint idx = (tok * a.heads + head) * HD + lane * 4 + i;
            const float att = float(bfloat(o[i] / ll));
            if (a.flags & 2) {
                out[idx] = bfloat(att);
            } else {
                const float g = float(gate[idx]);
                out[idx] = bfloat(att / (1.0f + exp(-g)));
            }
        }
    }
}

// Attention for few rows (decode, verify, the draft's block): the keys of a row are cut into `splits` runs, one
// threadgroup each, so that many threadgroups work on the 32 heads at once; `attention_merge` joins the runs.
// Partial layout: [row][head][split][2 + HD] floats: running max, sum of exponentials, then the HD values.
kernel void muse_attention_partial(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kcache [[buffer(1)]],
    device const bfloat* vcache [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant AttnDims& a [[buffer(4)]],
    constant uint& splits [[buffer(5)]],
    device const half* kscale [[buffer(6)]],
    device const half* koff [[buffer(7)]],
    device const half* vscale [[buffer(8)]],
    device const half* voff [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float mS[4], lS[4];
    threadgroup float accS[4][HD];
    const uint tok = tg.x, head = tg.y, sp = tg.z;
    const uint kvh = head / (a.heads / a.kv_heads);
    const uint pos = a.pos0 + tok;
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const uint hi = (a.flags & 1) ? a.pos0 + a.tokens - 1 : pos;
    const uint per = (hi + 1 - lo + splits - 1) / splits;
    const uint from = lo + sp * per;
    const uint to = min(hi + 1, from + per);
    float qv[4];
    for (int i = 0; i < 4; i++) qv[i] = float(q[(tok * a.heads + head) * HD + lane * 4 + i]);
    float m = -INFINITY, l = 0.0f, acc[4] = {0, 0, 0, 0};
    const uint quant = a.flags;
    for (uint j = from + sg; j < to; j += 4) {
        const uint slot = j % a.slots;
        float s = 0.0f;
        const float4 kk = kv4(kcache, kscale, kvh, a.slots, slot, lane, quant);
        for (int i = 0; i < 4; i++) s += qv[i] * kk[i];
        s = simd_sum(s) * a.scale;
        const float mn = max(m, s);
        const float c = exp(m - mn), p = exp(s - mn);
        l = l * c + p;
        const float4 vv = kv4(vcache, vscale, kvh, a.slots, slot, lane, quant);
        for (int i = 0; i < 4; i++) acc[i] = acc[i] * c + p * vv[i];
        m = mn;
    }
    if (lane == 0) {
        mS[sg] = m;
        lS[sg] = l;
    }
    for (int i = 0; i < 4; i++) accS[sg][lane * 4 + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float mm = max(max(mS[0], mS[1]), max(mS[2], mS[3]));
        float ll = 0.0f, o[4] = {0, 0, 0, 0};
        for (int s2 = 0; s2 < 4; s2++) {
            const float c = mS[s2] == -INFINITY ? 0.0f : exp(mS[s2] - mm);
            ll += lS[s2] * c;
            for (int i = 0; i < 4; i++) o[i] += accS[s2][lane * 4 + i] * c;
        }
        device float* dst = part + (((ulong)tok * a.heads + head) * splits + sp) * (HD + 2);
        if (lane == 0) {
            dst[0] = mm;
            dst[1] = ll;
        }
        for (int i = 0; i < 4; i++) dst[2 + lane * 4 + i] = o[i];
    }
}

// Joins the runs of `attention_partial`, applies the output gate. One threadgroup of 128 threads per (row, head).
kernel void muse_attention_merge(
    device const float* part [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant AttnDims& a [[buffer(3)]],
    constant uint& splits [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    const uint tok = tg.x, head = tg.y;
    device const float* src = part + ((ulong)tok * a.heads + head) * splits * (HD + 2);
    float mm = -INFINITY;
    for (uint s = 0; s < splits; s++) mm = max(mm, src[s * (HD + 2)]);
    float ll = 0.0f, o = 0.0f;
    for (uint s = 0; s < splits; s++) {
        const float ms = src[s * (HD + 2)];
        const float c = ms == -INFINITY ? 0.0f : exp(ms - mm);
        ll += src[s * (HD + 2) + 1] * c;
        o += src[s * (HD + 2) + 2 + t] * c;
    }
    const uint idx = (tok * a.heads + head) * HD + t;
    const float att = float(bfloat(o / ll));
    if (a.flags & 2) {
        out[idx] = bfloat(att);
    } else {
        out[idx] = bfloat(att / (1.0f + exp(-float(gate[idx]))));
    }
}

// logits = cap * tanh(logits * mult / cap)
kernel void muse_softcap(
    device float* logits [[buffer(0)]],
    constant float2& p [[buffer(1)]],  // (output_multiplier, cap)
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    logits[i] = p.y * tanh(logits[i] * p.x / p.y);
}

// dst[row][col0 + c] = src[row][c]  (collects layer outputs into the draft's feature rows)
kernel void muse_copy_cols(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint4& p [[buffer(2)]],  // rows, width, dst row stride, dst first column
    uint i [[thread_position_in_grid]]) {
    if (i >= p.x * p.y) return;
    dst[(i / p.y) * p.z + p.w + i % p.y] = src[i];
}

// ---- the draft model ----------------------------------------------------------------------------------------

struct ConvDims {
    uint rows;
    uint width;       // channels
    uint group;       // channels per group
    uint groups;
    uint side;        // 0: before the sublayer, 1: after
    uint block;       // rows of a block (the first row of a block has no previous tap)
    uint accumulate;  // 1: out = out + conv
    uint coef_stride; // elements per row of the coefficient rows (2 sides * 2 taps * groups)
};

// Two-tap dynamic convolution: conv[t, ch] = (b0[ch] + c[t, 0, ch / g]) x[t, ch] + (t >= 1) (b1[ch] + c[t, 1, ch / g]) x[t - 1, ch]
// The rows of an image over the embedding rows of its pads: h[dst + r] = rows[src + r] for r < count (fp16 rows of the image tower,
// bf16 hidden rows). Grid (width, count).
kernel void muse_inject_rows(
    device const half* rows [[buffer(0)]],
    device bfloat* h [[buffer(1)]],
    constant uint4& p [[buffer(2)]],  // first row of h, first row of rows, width
    uint2 i [[thread_position_in_grid]]) {
    if (i.x >= p.z) return;
    h[(p.x + i.y) * p.z + i.x] = bfloat(float(rows[(p.y + i.y) * p.z + i.x]));
}

kernel void muse_grouped_conv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* coef [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],  // [taps][width] of this side
    device bfloat* out [[buffer(3)]],
    constant ConvDims& d [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= d.rows * d.width) return;
    const uint row = i / d.width, ch = i % d.width, g = ch / d.group;
    device const bfloat* c = coef + (ulong)row * d.coef_stride + d.side * 2 * d.groups;
    float acc = (float(base[ch]) + float(c[g])) * float(x[i]);
    if (row % d.block >= 1) acc += (float(base[d.width + ch]) + float(c[d.groups + g])) * float(x[i - d.width]);
    const float r = float(bfloat(acc));
    out[i] = d.accumulate ? bfloat(float(out[i]) + r) : bfloat(r);
}

struct DrDims {
    uint rows;
    uint pos0;
    uint slots;
    uint heads;     // query heads to prepare (0 for context rows)
    uint kv_heads;
    float eps;
    float theta;
    uint pad;
};

// q / k: RMS norm over head_dim with weight, rope; k / v to the draft's ring (slot = position % slots)
kernel void muse_draft_qk(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const float* qw [[buffer(3)]],
    device const float* kw [[buffer(4)]],
    device bfloat* kcache [[buffer(5)]],
    device bfloat* vcache [[buffer(6)]],
    constant DrDims& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4];
    threadgroup float amx[4];
    threadgroup float row[HD];
    const uint tok = tg.x, head = tg.y;
    const bool isq = head < a.heads;
    const uint kvh = head - a.heads;
    const uint pos = a.pos0 + tok;
    if (!isq) vcache[((ulong)kvh * a.slots + pos % a.slots) * HD + t] = v[(tok * a.kv_heads + kvh) * HD + t];
    const float x = float(isq ? q[(tok * a.heads + head) * HD + t] : k[(tok * a.kv_heads + kvh) * HD + t]);
    const float s = simd_sum(x * x);
    if (lane == 0) tmp[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    float y = float(bfloat(x / sqrt(ss / float(HD) + a.eps))) * (isq ? qw[t] : kw[t]);
    y = float(bfloat(y));
    row[t] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = t % 64;
    const float ang = float(pos) * pow(a.theta, -float(i) / 64.0f);
    const float c = cos(ang), sn = sin(ang);
    const float lo = row[i], hi = row[i + 64];
    y = t < 64 ? lo * c - hi * sn : hi * c + lo * sn;
    if (isq) {
        q[(tok * a.heads + head) * HD + t] = bfloat(y);
    } else {
        kcache[((ulong)kvh * a.slots + pos % a.slots) * HD + t] = bfloat(y);
    }
}

// ---- the draft's candidates ---------------------------------------------------------------------------------

// The candidates of a drafted row are its 16 best logits in the order (value descending, then id ascending). The row is
// cut into chunks: threadgroup (c, r) keeps the 16 best of columns c * chunk .. (c + 1) * chunk of row r and writes them,
// best first, as (value bits, id) to out[(r * chunks + c) * 16 ..]; the host takes the 16 best of a row's chunks (the
// order is total, so they are the row's own 16 best). NaN is never a candidate; a chunk of fewer than 16 numbers pads
// with (-inf, 0xffffffff). Grid (chunks * 128, rows), threadgroups of 128.
constant constexpr uint TOP = 16;
constant constexpr uint TOP_THREADS = 128;

struct TopDims {
    uint vocab;   // columns of a row
    uint chunk;   // columns of a chunk
    uint chunks;  // chunks of a row
    uint pad;
};

inline bool top_before(float a, uint ia, float b, uint ib) {
    return a > b || (a == b && ia < ib);
}

kernel void muse_draft_top_candidates(
    device const float* logits [[buffer(0)]],
    device uint2* out [[buffer(1)]],
    constant TopDims& d [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float tv[TOP_THREADS * TOP];
    threadgroup uint ti[TOP_THREADS * TOP];
    float v[TOP];
    uint id[TOP];
#pragma unroll
    for (uint j = 0; j < TOP; j++) {
        v[j] = -INFINITY;
        id[j] = 0xffffffffu;
    }
    // each thread: the 16 best of its columns (every 128th of the chunk), sorted
    device const float* row = logits + (ulong)tg.y * d.vocab;
    const uint lo = tg.x * d.chunk, hi = min(lo + d.chunk, d.vocab);
    for (uint c = lo + t; c < hi; c += TOP_THREADS) {
        const float x = row[c];
        if (!top_before(x, c, v[TOP - 1], id[TOP - 1])) continue;
        v[TOP - 1] = x;
        id[TOP - 1] = c;
#pragma unroll
        for (uint j = TOP - 1; j > 0; j--) {
            const bool up = top_before(v[j], id[j], v[j - 1], id[j - 1]);
            const float a = v[j], b = v[j - 1];
            const uint ia = id[j], ib = id[j - 1];
            v[j - 1] = up ? a : b;
            v[j] = up ? b : a;
            id[j - 1] = up ? ia : ib;
            id[j] = up ? ib : ia;
        }
    }
#pragma unroll
    for (uint j = 0; j < TOP; j++) {
        tv[t * TOP + j] = v[j];
        ti[t * TOP + j] = id[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // pairs of sorted lists merged into their 16 best, halving the lists each round (a column is in one list only)
    for (uint lists = TOP_THREADS / 2; lists > 0; lists /= 2) {
        if (t < lists) {
            uint a = t * TOP, b = (t + lists) * TOP;
#pragma unroll
            for (uint j = 0; j < TOP; j++) {
                // (j picks so far: a and b are inside their lists)
                const bool fa = top_before(tv[a], ti[a], tv[b], ti[b]);
                v[j] = fa ? tv[a] : tv[b];
                id[j] = fa ? ti[a] : ti[b];
                a += fa ? 1 : 0;
                b += fa ? 0 : 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < lists) {
#pragma unroll
            for (uint j = 0; j < TOP; j++) {
                tv[t * TOP + j] = v[j];
                ti[t * TOP + j] = id[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < TOP) out[((ulong)tg.y * d.chunks + tg.x) * TOP + t] = uint2(as_type<uint>(tv[t]), ti[t]);
}
