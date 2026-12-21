// Muse Glimmer 1.5: causal attention on the matrix units with the cache rows as they lie in memory: bfloat rows (sliding layers) or INT8
// rows with a step each (global layers of the 2.5-bit edition). The matrix unit takes bfloat x bfloat and bfloat x INT8, so no row is converted:
//   scores = Q K^T, a key's step multiplies its column;  weights = exp(score), a value's step multiplies its column;  result += weights V.
// q and k have fixed lengths (RMS norm, qk_scale), so a score is at most qk_scale * sqrt(head_dim) and the exponentials need no running maximum:
// half of that bound is taken off, which keeps them inside fp32 and bfloat.
// A threadgroup of 4 simdgroups takes 32 query rows: each scores a quarter of STEP keys into threadgroup memory, then the four multiply the
// weights by the values together. Few large products: with 32 keys a product the results' way in and out of the matrix unit took
// most of the time (230 ms against 67 for 2048 rows at 20,000 keys).
// A sum of floats depends on the order, and the order on the columns of the keys. So that a branch of a tree of drafts gives the same bits as the same
// tokens one after the other, its last keys are laid out at their positions first (attention_tail_copy, attention_tail_rows).
// Same definition as `attention` of muse_ops.metal (the output gate sigmoid(g); no flag 1: rows that see each other).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct AttnDims {
    uint tokens;
    uint pos0;
    uint window;
    uint slots;
    uint heads;
    uint kv_heads;
    float scale;
    float eps;
    float qscale;
    float theta;
    uint flags;
};

constant constexpr uint HD = 128;
constant constexpr uint ROWS = 32;   // query rows of a threadgroup
constant constexpr uint STEP = 256;  // keys of a product (the slots and a run's keys are multiples)

// the keys of a call of few rows are cut into runs: the first run, their number, the keys of one
struct Runs {
    uint first;
    uint count;
    uint keys;
};
constant constexpr float LOG2E = 1.44269504089f;

using Ext = dextents<int32_t, 2>;
using Str = metal::array<int32_t, 2>;

// Rows of their own for the keys from position `first` on (TAIL of them), instead of the cache's.
constant constexpr uint TAIL = 2 * STEP;
template <typename T>
struct Tail {
    uint first;  // ~0: none
    device const T* k;
    device const T* v;
    device const half* ks;
    device const half* vs;
};

// The sums of one threadgroup over the keys [first, end): `total[r]` the weights of row r, and the weighted values, given to `store(row, column,
// value)` element by element. Row r belongs to token r / per; a token sees the cache and the tokens before it in the call, or, in a tree of drafts
// (`tree`: position and a bit per row of the call it sees), only its ancestors.
template <typename T, typename QT, typename F>
inline void attend(
    QT queries, device const T* kc, device const T* vc, device const half* ks, device const half* vs, bool steps, constant AttnDims& a,
    Tail<T> tail,
    threadgroup bfloat* P, threadgroup float* parts, thread float* total, uint first, uint end, uint pos0, uint per, uint rows, uint sg, uint lane,
    device const uint2* tree, F store) {
    constexpr uint PART = STEP / 4;
    constexpr auto dk = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, 32, HD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto dv = mpp::tensor_ops::matmul2d_descriptor(
        ROWS, HD, STEP, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<dk, execution_simdgroup> score;
    mpp::tensor_ops::matmul2d<dv, execution_simdgroups<4>> gather;
    tensor<device T, Ext, tensor_inline> K((device T*)kc, Ext(int(HD), int(a.slots)), Str{1, int(HD)});
    tensor<device T, Ext, tensor_inline> V((device T*)vc, Ext(int(HD), int(a.slots)), Str{1, int(HD)});
    tensor<device T, Ext, tensor_inline> TK((device T*)tail.k, Ext(int(HD), int(TAIL)), Str{1, int(HD)});
    tensor<device T, Ext, tensor_inline> TV((device T*)tail.v, Ext(int(HD), int(TAIL)), Str{1, int(HD)});
    tensor<threadgroup bfloat, Ext, tensor_inline> W(P, Ext(int(STEP), int(ROWS)), Str{1, int(STEP)});
    auto q = queries.template slice<int(HD), int(ROWS)>(0, 0);
    auto w = W.template slice<int(STEP), int(ROWS)>(0, 0);
    using KT = decltype(K.template slice<int(HD), 32>(0, 0));
    using VT = decltype(V.template slice<int(HD), int(STEP)>(0, 0));
    auto S = score.template get_destination_cooperative_tensor<decltype(q), KT, float>();
    auto O = gather.template get_destination_cooperative_tensor<decltype(w), VT, float>();
    const ushort cap = O.get_capacity();
    for (ushort i = 0; i < cap; i++) O[i] = 0.0f;
    ushort col[32], row[32];
    uint lo[32], hi[32], sees[32];
    float sums[32];
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 32; i++) {
        const auto x = S.get_multidimensional_index(i);
        col[i] = ushort(x[0]);
        row[i] = ushort(x[1]);
        sums[i] = 0.0f;
        const uint p = pos0 + row[i] / per;
        const uint at = tree ? tree[row[i] / per].x : p;  // (its window goes by the position, its keys by the slots)
        sees[i] = tree ? tree[row[i] / per].y : ~0u;
        lo[i] = a.window != 0 && at + 1 > a.window ? at + 1 - a.window : 0;
        hi[i] = row[i] < rows ? min(p + 1, end) : 0;  // no key
    }
    const float scale = a.scale * LOG2E, off = 0.5f * a.qscale * sqrt(float(HD)) * LOG2E;
    for (uint kk = first / STEP * STEP; kk < end; kk += STEP) {
        const bool own = kk >= tail.first;
        const uint s0 = own ? kk - tail.first : kk % a.slots;
        device const half* kst = own ? tail.ks : ks;
        device const half* vst = own ? tail.vs : vs;
        for (uint h = sg * PART; h < (sg + 1) * PART; h += 32) {
            const uint k = kk + h;
            if (k < end) {
                auto kt = (own ? TK : K).template slice<int(HD), 32>(0, int(s0 + h));
                score.run(q, kt, S);
            }
            _Pragma("clang loop unroll(full)")
            for (ushort i = 0; i < 32; i++) {
                const uint c = k + col[i], slot = s0 + h + col[i];
                const bool ok = c >= lo[i] && c < hi[i] && (c < a.pos0 || ((sees[i] >> ((c - a.pos0) & 31)) & 1));
                const float e = ok ? fast::exp2(S[i] * (steps ? float(kst[slot]) : 1.0f) * scale - off) : 0.0f;
                sums[i] += e;
                P[row[i] * STEP + h + col[i]] = bfloat(steps && ok ? e * float(vst[slot]) : e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto vt = (own ? TV : V).template slice<int(HD), int(STEP)>(0, int(s0));
        gather.run(w, vt, O);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)")
    for (ushort r = 0; r < ROWS; r++) {
        float t = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 32; i++) t += row[i] == r ? sums[i] : 0.0f;
        t = simd_sum(t);
        if (lane == 0) parts[sg * ROWS + r] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (ushort r = 0; r < ROWS; r++) total[r] = parts[r] + parts[ROWS + r] + parts[2 * ROWS + r] + parts[3 * ROWS + r];
    for (ushort i = 0; i < cap; i++) {
        if (!O.is_valid_element(i)) continue;
        const auto x = O.get_multidimensional_index(i);
        if (uint(x[1]) < rows) store(uint(x[1]), uint(x[0]), O[i]);
    }
}

inline bfloat gated(float v, bfloat g, uint flags) {
    const float att = float(bfloat(v));
    return bfloat(flags & 2 ? att : att / (1.0f + exp(-float(g))));
}

// ---- many rows: 32 tokens of one head. Grid (ceil(tokens / 32) * 128, heads), threadgroup 128.
template <typename T>
kernel void attention_many_rows(
    device const bfloat* q [[buffer(0)]],  // [tokens][heads][128]
    device const T* kcache [[buffer(1)]],  // [kv_heads][slots][128]
    device const T* vcache [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],  // [tokens][heads * 128] (pre-sigmoid)
    device bfloat* out [[buffer(4)]],         // [tokens][heads * 128]
    constant AttnDims& a [[buffer(5)]],
    device const half* kscale [[buffer(6)]],  // [kv_heads][slots] (INT8 rows)
    device const half* vscale [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat P[ROWS * STEP];
    threadgroup float parts[4 * ROWS];
    const uint q0 = tg.x * ROWS, head = tg.y, rows = min(ROWS, a.tokens - q0);
    const uint p0 = a.pos0 + q0, first = a.window != 0 && p0 + 1 > a.window ? p0 + 1 - a.window : 0;
    const ulong at = (ulong)(head / (a.heads / a.kv_heads)) * a.slots;
    tensor<device bfloat, Ext, tensor_inline> Q(
        (device bfloat*)q + ((ulong)q0 * a.heads + head) * HD, Ext(int(HD), int(ROWS)), Str{1, int(a.heads * HD)});
    float total[ROWS];
    attend(Q, kcache + at * HD, vcache + at * HD, kscale + at, vscale + at, is_same_v<T, int8_t>, a, Tail<T>{~0u, kcache, vcache, kscale, vscale}, P, parts, total, first, p0 + rows, p0, 1,
           rows, sg, lane, nullptr, [&](uint r, uint c, float v) {
               const ulong x = ((ulong)(q0 + r) * a.heads + head) * HD + c;
               out[x] = gated(v / total[r], gate[x], a.flags);
           });
}

// ---- up to 16 rows: 2 tokens x the 16 heads of a KV head, and the keys of one run (runs begin at multiples of their size whatever the rows, so
// a token's result has the same bits in every call). part [run][tokens][heads][1 + 128]: the weights' sum and the weighted values; joined by
// attention_join. Grid (ceil(tokens / 2) * 128, kv_heads, runs), threadgroup 128.
template <typename T>
kernel void attention_few_rows(
    device const bfloat* q [[buffer(0)]],
    device const T* kcache [[buffer(1)]],
    device const T* vcache [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant AttnDims& a [[buffer(4)]],
    constant Runs& runs [[buffer(5)]],
    device const half* kscale [[buffer(6)]],
    device const half* vscale [[buffer(7)]],
    device const uint2* tree [[buffer(8)]],  // read with flag 16
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat P[ROWS * STEP];
    threadgroup bfloat4 Qs[ROWS * HD / 4];
    threadgroup float parts[4 * ROWS];
    const uint t0 = tg.x * 2, kvh = tg.y, rows = min(2u, a.tokens - t0) * 16;
    const uint first = (runs.first + tg.z) * runs.keys, end = min(first + runs.keys, a.pos0 + t0 + rows / 16);
    const ulong at = (ulong)kvh * a.slots;
    for (uint i = t; i < ROWS * HD / 4; i += 128) {
        const uint r = i / 32;
        Qs[i] = r < rows
                    ? *((device const bfloat4*)(q + ((ulong)(t0 + r / 16) * a.heads + kvh * 16 + r % 16) * HD) + i % 32)
                    : bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, Ext, tensor_inline> Q((threadgroup bfloat*)Qs, Ext(int(HD), int(ROWS)), Str{1, int(HD)});
    float total[ROWS];
    auto row = [&](uint r) {
        return part + (((ulong)tg.z * a.tokens + t0 + r / 16) * a.heads + kvh * 16 + r % 16) * (HD + 1);
    };
    attend(Q, kcache + at * HD, vcache + at * HD, kscale + at, vscale + at, is_same_v<T, int8_t>, a, Tail<T>{~0u, kcache, vcache, kscale, vscale}, P, parts, total, first, end, a.pos0 + t0,
           16, rows, sg, lane, a.flags & 16 ? tree + t0 : nullptr, [&](uint r, uint c, float v) { row(r)[1 + c] = v; });
    if (t < rows) row(t)[0] = total[t];
}

// ---- the rows of a tree that are not on its first path (`list`: their numbers): the keys and values of the call's positions, in the order of the positions, as
// the cache would hold them had the path come alone. From the STEP boundary below pos0 on: TAIL rows per (entry of the list, KV head).
// Grid (TAIL, entries * kv_heads): a thread copies a row.
template <typename T>
kernel void attention_tail_copy(
    device const T* kcache [[buffer(0)]],
    device const T* vcache [[buffer(1)]],
    device const half* kscale [[buffer(2)]],
    device const half* vscale [[buffer(3)]],
    device T* tk [[buffer(4)]],
    device T* tv [[buffer(5)]],
    device half* ts [[buffer(6)]],  // steps of the keys, then of the values
    constant AttnDims& a [[buffer(7)]],
    device const uint2* tree [[buffer(8)]],
    device const uint* list [[buffer(9)]],
    uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
    const uint kvh = id.y % a.kv_heads, row = list[id.y / a.kv_heads], c = a.pos0 / STEP * STEP + id.x;
    const uint pos = tree[row].x;
    if (c / STEP > pos / STEP) return;  // (no product reaches it)
    uint from = c;
    if (c >= a.pos0 && c <= pos) {
        // the ancestor at this position: the rows of a path are in the order of their depth
        uint sees = tree[row].y;
        for (uint d = a.pos0; d < c; d++) sees &= sees - 1;
        from = a.pos0 + ctz(sees);
    }
    const ulong src = (ulong)kvh * a.slots + from % a.slots, dst = (ulong)id.y * TAIL + id.x;
    constexpr uint N = HD * sizeof(T) / 16;
    device const uint4 *ks = (device const uint4*)(kcache + src * HD), *vs = (device const uint4*)(vcache + src * HD);
    device uint4 *kd = (device uint4*)(tk + dst * HD), *vd = (device uint4*)(tv + dst * HD);
    // The rest of the last product's keys: zeros. Layers with INT8 and with bfloat rows share this memory, and what one leaves can be an infinity to
    // the other: a weight of zero does not remove it.
    const bool used = c <= pos;
    for (uint i = 0; i < N; i++) {
        kd[i] = used ? ks[i] : uint4(0);
        vd[i] = used ? vs[i] : uint4(0);
    }
    if (is_same_v<T, int8_t>) {
        ts[dst] = used ? kscale[src] : 0.0h;
        ts[(ulong)grid.x * grid.y + dst] = used ? vscale[src] : 0.0h;
    }
}

// The runs that reach the call's positions again for those rows, over their own tails: the entries of `part` attention_few_rows left for them are
// replaced. Grid (entries * 128, kv_heads, runs from pos0 on), threadgroup 128.
template <typename T>
kernel void attention_tail_rows(
    device const bfloat* q [[buffer(0)]],
    device const T* kcache [[buffer(1)]],
    device const T* vcache [[buffer(2)]],
    device float* part [[buffer(3)]],
    constant AttnDims& a [[buffer(4)]],
    constant Runs& runs [[buffer(5)]],
    device const half* kscale [[buffer(6)]],
    device const half* vscale [[buffer(7)]],
    device const uint2* tree [[buffer(8)]],
    device const uint* list [[buffer(9)]],
    device const T* tk [[buffer(10)]],
    device const T* tv [[buffer(11)]],
    device const half* ts [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 groups [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat P[ROWS * STEP];
    threadgroup bfloat4 Qs[ROWS * HD / 4];
    threadgroup float parts[4 * ROWS];
    const uint tok = list[tg.x], kvh = tg.y, pos = tree[tok].x;
    const uint run = a.pos0 / runs.keys - runs.first + tg.z, first = (runs.first + run) * runs.keys;
    const uint end = min(first + runs.keys, pos + 1);
    const ulong at = (ulong)kvh * a.slots, own = (ulong)(tg.x * a.kv_heads + kvh) * TAIL, all = (ulong)groups.x * a.kv_heads * TAIL;
    for (uint i = t; i < ROWS * HD / 4; i += 128) {
        const uint r = i / 32;
        Qs[i] = r < 16 ? *((device const bfloat4*)(q + ((ulong)tok * a.heads + kvh * 16 + r) * HD) + i % 32) : bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, Ext, tensor_inline> Q((threadgroup bfloat*)Qs, Ext(int(HD), int(ROWS)), Str{1, int(HD)});
    const Tail<T> tail = {a.pos0 / STEP * STEP, tk + own * HD, tv + own * HD, ts + own, ts + all + own};
    float total[ROWS];
    auto row = [&](uint r) { return part + (((ulong)run * a.tokens + tok) * a.heads + kvh * 16 + r) * (HD + 1); };
    attend(Q, kcache + at * HD, vcache + at * HD, kscale + at, vscale + at, is_same_v<T, int8_t>, a, tail, P, parts, total, first, end, pos, 16, 16,
           sg, lane, nullptr, [&](uint r, uint c, float v) { row(r)[1 + c] = v; });
    if (t < 16) row(t)[0] = total[t];
}

// Grid (128, tokens * heads), threadgroup 128.
kernel void muse_attention_rows_join_nax(
    device const float* part [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant AttnDims& a [[buffer(3)]],
    constant Runs& runs [[buffer(4)]],
    uint2 id [[thread_position_in_grid]]) {
    float s = 0.0f, o = 0.0f;
    for (uint r = 0; r < runs.count; r++) {
        device const float* p = part + ((ulong)r * a.tokens * a.heads + id.y) * (HD + 1);
        s += p[0];
        o += p[1 + id.x];
    }
    const ulong x = (ulong)id.y * HD + id.x;
    out[x] = gated(o / s, gate[x], a.flags);
}

#define ATTENTION(T, N)                                                                                                     \
    template [[host_name("muse_attention_rows_many_" #N "_nax")]] kernel void attention_many_rows<T>(                                        \
        device const bfloat*, device const T*, device const T*, device const bfloat*, device bfloat*, constant AttnDims&, \
        device const half*, device const half*, uint2, uint, uint);                                                         \
    template [[host_name("muse_attention_rows_few_" #N "_nax")]] kernel void attention_few_rows<T>(                                          \
        device const bfloat*, device const T*, device const T*, device float*, constant AttnDims&, constant Runs&,       \
        device const half*, device const half*, device const uint2*, uint3, uint, uint, uint);                              \
    template [[host_name("muse_attention_rows_tail_copy_" #N "_nax")]] kernel void attention_tail_copy<T>(                                   \
        device const T*, device const T*, device const half*, device const half*, device T*, device T*, device half*,      \
        constant AttnDims&, device const uint2*, device const uint*, uint2, uint2);                                         \
    template [[host_name("muse_attention_rows_tail_" #N "_nax")]] kernel void attention_tail_rows<T>(                                        \
        device const bfloat*, device const T*, device const T*, device float*, constant AttnDims&, constant Runs&,         \
        device const half*, device const half*, device const uint2*, device const uint*, device const T*, device const T*, \
        device const half*, uint3, uint3, uint, uint, uint);
ATTENTION(bfloat, bf16)
ATTENTION(int8_t, i8)
