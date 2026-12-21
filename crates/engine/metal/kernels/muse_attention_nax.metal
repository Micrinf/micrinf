// Muse Glimmer 1.5: causal attention of many query rows (prefill) on the matrix units (NAX) of the M5. Compiled after the
// MLX steel NAX header (kernels/nax.metal of the Metal engine). A threadgroup of 4 simdgroups takes 64 query rows of one
// head, a simdgroup 16 rows; the keys come in blocks of 32: S = Q K^T (fp32 accumulation), the online softmax, then
// O += P V with P rounded to bfloat. K and V fragments are read straight from the cache (bfloat rows, or INT8
// rows of the global layers, dequantized to bfloat while they are loaded), so nothing goes through threadgroup memory
// and the simdgroups need no barrier. The same definition as `attention` of muse_ops.metal: the window, the ring slots
// (position % slots), the output gate sigmoid(g) (flag 2: none). Rows of one call do not see each other beyond the
// causal order (flag 1 is not supported: calls with that flag use `attention`).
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
constant constexpr uint BK = 32;
constant constexpr float NEG = -3.40282346638528859811704183484516925e+38f;

struct MuMax {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); }
};
struct MuSum {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return x + y; }
};
struct MuMul {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return x * y; }
};
struct MuExpSub {
    template <typename T>
    METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); }
};

using Frag = metal::vec<bfloat, 8>;

// One 16 x 16 fragment of K or V: rows j0 .. j0 + 15 of the cache (ring slot j % slots), columns c0 .. c0 + 15; a thread
// holds 4 columns of two rows. Rows past `last` (not written yet) are zero.
template <uint QUANT>
METAL_FUNC void load_frag(thread Frag& f, device const bfloat* base, device const half* sc, device const half* of,
                          uint kvh, uint slots, uint j0, uint c0, uint last, short2 cc) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
        const uint j = j0 + cc.y + i * 8;
        const uint c = c0 + cc.x;
        if (j <= last) {
            const ulong item = (ulong)kvh * slots + j % slots;
            if (QUANT == 2) {
                // INT8 rows: 128 signed bytes and one fp16 scale per (kv head, slot)
                const char4 q8 = *((device const char4*)((device const char*)base + item * HD + c));
                const float s = float(sc[item]);
                f[i * 4 + 0] = bfloat(float(q8.x) * s);
                f[i * 4 + 1] = bfloat(float(q8.y) * s);
                f[i * 4 + 2] = bfloat(float(q8.z) * s);
                f[i * 4 + 3] = bfloat(float(q8.w) * s);
            } else {
                const bfloat4 v = *((device const bfloat4*)(base + item * HD + c));
                f[i * 4 + 0] = v[0];
                f[i * 4 + 1] = v[1];
                f[i * 4 + 2] = v[2];
                f[i * 4 + 3] = v[3];
            }
        } else {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 4; e++) f[i * 4 + e] = bfloat(0.0f);
        }
    }
}

// Grid: (ceil(tokens / 64) * 128, heads, 1), threadgroup (128, 1, 1).
template <uint QUANT>
kernel void attention_prefill_nax_t(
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
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short TD = HD / 16;
    using stile_t = NAXTile<float, 1, 2>;
    using otile_t = NAXTile<float, 1, TD>;
    const int q0 = int(tg.x) * 64 + int(sg) * 16;
    const int rows = min(16, int(a.tokens) - q0);
    if (rows <= 0) return;
    const uint head = tg.y, kvh = head / (a.heads / a.kv_heads);
    const int QS = int(a.heads * HD);
    const short2 cc = BaseNAXFrag::get_coord();
    const uint last = a.pos0 + a.tokens - 1;  // the newest position of the cache
    NAXTile<bfloat, 1, 1> Qt[TD];
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
        device const bfloat* src = q + (size_t)q0 * QS + head * HD + id * 16;
        if (rows < 16) Qt[id].load_rows(src, QS, rows);
        else Qt[id].load(src, QS);
    }
    otile_t Ot;
    Ot.clear();
    constexpr short kRowsPT = otile_t::kRowsPerThread;
    metal::vec<float, kRowsPT> mx, sum;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) {
        mx[i] = NEG;
        sum[i] = 0.0f;
    }
    const uint p_first = a.pos0 + q0, p_last = p_first + rows - 1;
    const uint kmin = (a.window != 0 && p_first + 1 > a.window) ? p_first + 1 - a.window : 0;
    const float scale2 = a.scale * 1.44269504089f;
    for (uint kb = kmin / BK; kb <= p_last / BK; kb++) {
        stile_t St;
        St.clear();
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TD; id++) {
            Frag k0, k1;
            load_frag<QUANT>(k0, kcache, kscale, koff, kvh, a.slots, kb * BK, id * 16, last, cc);
            load_frag<QUANT>(k1, kcache, kscale, koff, kvh, a.slots, kb * BK + 16, id * 16, last, cc);
            stile_t::NAXFrag_t::mma(St.frag_at(0, 0), St.frag_at(0, 1), Qt[id].frag_at(0, 0), metal::false_type{}, k0, k1,
                                    metal::true_type{});
        }
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) St.elems()[ii] *= scale2;
        // causal order and window; rows past the call's last row are not stored
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            thread auto& fg = St.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL
            for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
                STEEL_PRAGMA_UNROLL
                for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
                    const uint r = p_first + ii * stile_t::kFragRowsJump + cc.y;
                    const uint c = kb * BK + ik * 16 + jj + cc.x;
                    const bool ok = c <= r && (a.window == 0 || c + a.window > r);
                    const short loc = ii * stile_t::kFragThrCols + jj;
                    fg[loc] = ok ? fg[loc] : NEG;
                }
            }
        }
        metal::vec<float, kRowsPT> nm, factor;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) nm[i] = mx[i];
        St.template row_reduce<MuMax>(nm);
        St.template row_bin_op<MuExpSub>(nm);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) {
            factor[i] = fast::exp2(mx[i] - nm[i]);
            mx[i] = nm[i];
            sum[i] *= factor[i];
        }
        St.template row_reduce<MuSum>(sum);
        Ot.template row_bin_op<MuMul>(factor);
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            Frag p;
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) p[e] = bfloat(St.frag_at(0, ik)[e]);
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < TD; id += 2) {
                Frag v0, v1;
                load_frag<QUANT>(v0, vcache, vscale, voff, kvh, a.slots, kb * BK + ik * 16, id * 16, last, cc);
                load_frag<QUANT>(v1, vcache, vscale, voff, kvh, a.slots, kb * BK + ik * 16, id * 16 + 16, last, cc);
                otile_t::NAXFrag_t::mma(Ot.frag_at(0, id), Ot.frag_at(0, id + 1), p, metal::false_type{}, v0, v1,
                                        metal::false_type{});
            }
        }
    }
    metal::vec<float, kRowsPT> rcp;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) rcp[i] = 1.0f / sum[i];
    Ot.template row_bin_op<MuMul>(rcp);
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
        thread auto& fr = Ot.frag_at(0, id);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < otile_t::kElemsPerFrag; e++) {
            const short2 ec = otile_t::NAXFrag_t::get_coord(e);
            if (ec.y < rows) {
                const size_t idx = ((size_t)(q0 + ec.y) * a.heads + head) * HD + id * 16 + ec.x;
                const float att = float(bfloat(fr[e]));
                if (a.flags & 2) {
                    out[idx] = bfloat(att);
                } else {
                    out[idx] = bfloat(att / (1.0f + exp(-float(gate[idx]))));
                }
            }
        }
    }
}

template [[host_name("muse_attention_prefill_bf16_nax")]] kernel void attention_prefill_nax_t<0>(
    device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    constant AttnDims&, device const half*, device const half*, device const half*, device const half*, uint3, uint);
template [[host_name("muse_attention_prefill_i8_nax")]] kernel void attention_prefill_nax_t<2>(
    device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    constant AttnDims&, device const half*, device const half*, device const half*, device const half*, uint3, uint);

// Attention of a few query rows (decode, verify, the draft's block) on the matrix units. The 16 query heads that share a KV
// head are the 16 rows of the matrix unit's tile (all of one token, so they share the key range and the mask); the keys of
// a token are cut into runs of whole blocks of 32 (the run size follows from the token's own key range only, so a row's
// result does not depend on the other rows of the call), one simdgroup per (token, KV head, run). The run's unnormalized
// result leaves the same partial layout as `attention_partial` (running max in the natural log domain, sum of the
// exponentials, the head's 128 values), joined by `attention_merge`.
// Grid: (tokens * 128, kv_heads, runs / 4), threadgroup (128, 1, 1): simdgroup s of threadgroup z takes run z * 4 + s.
template <uint QUANT>
kernel void attention_few_nax_t(
    device const bfloat* q [[buffer(0)]],       // [tokens][heads][128]
    device const bfloat* kcache [[buffer(1)]],  // [kv_heads][slots][128]
    device const bfloat* vcache [[buffer(2)]],
    device float* part [[buffer(3)]],           // [tokens][heads][runs][2 + 128]
    constant AttnDims& a [[buffer(4)]],
    constant uint& runs [[buffer(5)]],
    device const half* kscale [[buffer(6)]],
    device const half* koff [[buffer(7)]],
    device const half* vscale [[buffer(8)]],
    device const half* voff [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short TD = HD / 16;
    using stile_t = NAXTile<float, 1, 2>;
    using otile_t = NAXTile<float, 1, TD>;
    const uint tok = tg.x, kvh = tg.y, run = tg.z * 4 + sg;
    const uint group = a.heads / a.kv_heads;  // 16
    const int QS = int(a.heads * HD);
    const short2 cc = BaseNAXFrag::get_coord();
    const uint last = a.pos0 + a.tokens - 1;
    const uint pos = a.pos0 + tok;
    const uint lo = (a.window != 0 && pos + 1 > a.window) ? pos + 1 - a.window : 0;
    const uint hi = (a.flags & 1) ? last : pos;
    const uint b_lo = lo / BK, b_hi = hi / BK;
    const uint per = (b_hi - b_lo + 1 + runs - 1) / runs;
    const uint kb0 = b_lo + run * per, kb1 = min(b_hi + 1, kb0 + per);
    device float* dst0 = part + (((ulong)tok * a.heads + kvh * group) * runs + run) * (HD + 2);
    const ulong head_stride = (ulong)runs * (HD + 2);
    NAXTile<bfloat, 1, 1> Qt[TD];
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
        Qt[id].load(q + (size_t)tok * QS + (size_t)kvh * group * HD + id * 16, int(HD));
    }
    otile_t Ot;
    Ot.clear();
    constexpr short kRowsPT = otile_t::kRowsPerThread;
    metal::vec<float, kRowsPT> mx, sum;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; i++) {
        mx[i] = NEG;
        sum[i] = 0.0f;
    }
    const float scale2 = a.scale * 1.44269504089f;
    for (uint kb = kb0; kb < kb1; kb++) {
        stile_t St;
        St.clear();
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < TD; id++) {
            Frag k0, k1;
            load_frag<QUANT>(k0, kcache, kscale, koff, kvh, a.slots, kb * BK, id * 16, last, cc);
            load_frag<QUANT>(k1, kcache, kscale, koff, kvh, a.slots, kb * BK + 16, id * 16, last, cc);
            stile_t::NAXFrag_t::mma(St.frag_at(0, 0), St.frag_at(0, 1), Qt[id].frag_at(0, 0), metal::false_type{}, k0, k1,
                                    metal::true_type{});
        }
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) St.elems()[ii] *= scale2;
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            thread auto& fg = St.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL
            for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
                STEEL_PRAGMA_UNROLL
                for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
                    const uint c = kb * BK + ik * 16 + jj + cc.x;
                    const bool ok = c >= lo && c <= hi;
                    const short loc = ii * stile_t::kFragThrCols + jj;
                    fg[loc] = ok ? fg[loc] : NEG;
                }
            }
        }
        metal::vec<float, kRowsPT> nm, factor;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) nm[i] = mx[i];
        St.template row_reduce<MuMax>(nm);
        St.template row_bin_op<MuExpSub>(nm);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kRowsPT; i++) {
            factor[i] = fast::exp2(mx[i] - nm[i]);
            mx[i] = nm[i];
            sum[i] *= factor[i];
        }
        St.template row_reduce<MuSum>(sum);
        Ot.template row_bin_op<MuMul>(factor);
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            Frag p;
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; e++) p[e] = bfloat(St.frag_at(0, ik)[e]);
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < TD; id += 2) {
                Frag v0, v1;
                load_frag<QUANT>(v0, vcache, vscale, voff, kvh, a.slots, kb * BK + ik * 16, id * 16, last, cc);
                load_frag<QUANT>(v1, vcache, vscale, voff, kvh, a.slots, kb * BK + ik * 16, id * 16 + 16, last, cc);
                otile_t::NAXFrag_t::mma(Ot.frag_at(0, id), Ot.frag_at(0, id + 1), p, metal::false_type{}, v0, v1,
                                        metal::false_type{});
            }
        }
    }
    // the max is in the log2 domain of the scores; the merge works with natural logarithms
    if (cc.x == 0) {
        for (short r = 0; r < kRowsPT; r++) {
            device float* d = dst0 + (ulong)(r * 8 + cc.y) * head_stride;
            d[0] = kb0 >= kb1 ? -INFINITY : mx[r] * 0.69314718056f;  // an empty run: the merge skips -inf
            d[1] = sum[r];
        }
    }
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id++) {
        thread auto& fr = Ot.frag_at(0, id);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < otile_t::kElemsPerFrag; e++) {
            const short2 ec = otile_t::NAXFrag_t::get_coord(e);
            dst0[(ulong)ec.y * head_stride + 2 + id * 16 + ec.x] = fr[e];
        }
    }
}

template [[host_name("muse_attention_few_bf16_nax")]] kernel void attention_few_nax_t<0>(
    device const bfloat*, device const bfloat*, device const bfloat*, device float*, constant AttnDims&, constant uint&,
    device const half*, device const half*, device const half*, device const half*, uint3, uint);
template [[host_name("muse_attention_few_i8_nax")]] kernel void attention_few_nax_t<2>(
    device const bfloat*, device const bfloat*, device const bfloat*, device float*, constant AttnDims&, constant uint&,
    device const half*, device const half*, device const half*, device const half*, uint3, uint);
