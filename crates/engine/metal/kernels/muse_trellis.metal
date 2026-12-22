// Muse Glimmer 1.5 kernels: the linear layers of the 2.5-bit edition (trellis codes, src/codes.rs).
//
// A row of W is n / 128 segments of 128 weights; a segment is NB / 32 little-endian words, state t = the 16 bits from bit
// p_t = (t + 1) NB / 128 - NB / 128 of the (cyclic) stream, the weight's rotated-domain value is CB[state] * scale[row] with the
// codebook of codes.rs (3INST: ((s MUL + ADD) & MASK) ^ XOR read as two fp16, added in fp16). W = blockwise Hadamard
// (blocks of 512 columns, unnormalized: the scale holds 1 / sqrt(512)) times the signs, so
//   y[m, r] = scale[r] * sum_c CB[state[r, c]] * x'[m, c],   x' = blockwise H512 (signs * x).
//
// The products are INT8 x INT8: CB = code / 32 (|code| <= 127 for both codebooks, rounding error 0.8 % and 1.0 % of a weight's
// standard deviation), x' = code * step with one step per row and piece of 6656 columns. The sum of a piece is a whole number, so
//   y[m, r] = scale[r] / 32 * sum_pieces step[piece, m] * sum
// has the same bits whatever the number of tokens, the kernel or the order of the sum.
// The words of a matrix are `[row / 32][segment][word][row % 32]` (src/weights.rs packs them at load: a simdgroup with a row per
// lane reads one line per word), the embedding's `[row][segment][word]`.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct TDims {
    uint m;    // rows of x (tokens)
    uint n;    // rows of W
    uint k;    // columns of W (a multiple of 512)
    uint pad;
};

// codebook 0: C5 (every layer matrix and the head), 1: C8 (8-bit matrices: the embedding, the draft's convolution projections and selector codebooks)
template <uint BOOK>
inline uint mix(uint s) {
    constexpr uint MUL = BOOK == 0 ? 936265119u : 293839371u;
    constexpr uint ADD = BOOK == 0 ? 888060807u : 3955853116u;
    constexpr uint MASK = BOOK == 0 ? 0x8FFF9FFFu : 0x9FFF9FFFu;
    constexpr uint XOR = BOOK == 0 ? 0x30E52248u : 0x2085234Eu;
    return ((s * MUL + ADD) & MASK) ^ XOR;
}

template <uint BOOK>
inline float cb(uint s) {
    const half2 h = as_type<half2>(mix<BOOK>(s));
    return float(half(h.x + h.y));
}

constant constexpr float UNIT = 1.0f / 32.0f;  // a code's worth
constant constexpr uint PIECE = 52;            // segments of a piece

// The codebook value of state t of a segment held in registers (t is a compile-time constant after unrolling), as two fp16 to add.
template <uint NB>
inline uint value(thread const uint* w, uint t) {
    constexpr uint NW = NB / 32;
    const uint p = (t + 1) * NB / 128 - NB / 128;
    const uint wi = p >> 5, sh = p & 31;
    const uint s = sh <= 16 ? w[wi] >> sh : (w[wi] >> sh) | (w[wi + 1 < NW ? wi + 1 : 0] << (32 - sh));
    return mix<NB == 1024 ? 1 : 0>(s & 0xFFFFu);
}

// 1536 + the code of a value: fp16 numbers of that size are whole, so the sum rounds to the code and its low byte is the code
inline ushort biased(uint v) {
    const half2 h = as_type<half2>(v);
    return as_type<ushort>(fma(half(h.x + h.y), 32.0h, 1536.0h));
}

// Template keys below 32 denote the word count of a BCQ segment. Trellis keys are bit counts.
constant constexpr uint H8U = 10, R16U = 11;
template <uint NB> constexpr uint word_count() { return NB < 32 ? NB : NB / 32; }

// Four simultaneous byte lanes. H8 extends four information bits by XOR with their parity.
constant constexpr uint ONES = 0x01010101u;
inline uint parity4(uint x) { return ((x * ONES) >> 24) & 1u; }
inline uint hamming(uint info, bool second) {
    return second ? info ^ (parity4(info) * ONES) : info;
}

template <uint NW>
inline uint bcq_codes(thread const uint* w, uint t) {
    const uint b = t / 8;
    const bool second = (t & 4) != 0;
    const uint free_bits = (w[t / 16] >> (2 * ((t / 4) & 3))) & 0x03030303u;
    // Bias by 128 before mapping to signed bytes so arithmetic cannot carry between lanes.
    if constexpr (NW == H8U) {
        const uint info = (w[8 + b / 8] >> (b & 7)) & ONES;
        const uint z = hamming(info, second) | (free_bits << 1);
        return (36u * z + 2u * ONES) ^ 0x80808080u;
    } else {
        // Each pair carries u and u XOR v. The last bit of u stores the repeated low bit.
        const uint k = b / 2, raw = w[8 + k / 4] >> (2 * (k & 3));
        const uint a = raw & ONES, low = (raw >> 1) & 0x00010101u;
        const uint u = second ? low | (parity4(a ^ low) << 24) : a;
        const uint v = (b & 1) ? hamming((w[10] >> k) & ONES, second) : 0;
        const uint z = (((raw >> 25) & 1) * ONES) | ((u ^ v) << 1) | (free_bits << 2);
        return (16u * z + 8u * ONES) ^ 0x80808080u;
    }
}

// the codes of states t .. t + 3, one per byte
template <uint NB>
inline uint codes4(thread const uint* w, uint t) {
    if constexpr (NB < 32) return bcq_codes<NB>(w, t);
    else return as_type<uint>(uchar4(ushort4(
        biased(value<NB>(w, t)), biased(value<NB>(w, t + 1)), biased(value<NB>(w, t + 2)), biased(value<NB>(w, t + 3)))));
}

// The words of segment g of row `row` of a matrix with `segs` segments per row.
template <uint NB>
inline void load_segment(device const uint* W, uint row, uint g, uint segs, thread uint* w) {
    constexpr uint NW = word_count<NB>();
    if constexpr (NB < 32) {
        // The shard already stores [row / 32][segment][row % 32][word].
        device const uint* src = W + (((ulong)(row / 32) * segs + g) * 32 + row % 32) * NW;
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < NW; i++) w[i] = src[i];
        return;
    }
    device const uint* p = W + (ulong)((row >> 5) * segs + g) * NW * 32 + (row & 31);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < NW; i++) w[i] = p[i * 32];
}

// x' = blockwise H512 of the `width` values in v (at most 6656; thread t wrote the columns t, t + 256, ...) as codes, and their
// step. 256 threads.
inline float rotate_loaded(
    device char4* out, uint width, threadgroup float* v, threadgroup float* red, uint t, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1; len < 512; len <<= 1) {
        for (uint b = t; b < width / 2; b += 256) {
            const uint i = (b / len) * 2 * len + b % len;
            const float p = v[i], q = v[i + len];
            v[i] = p + q;
            v[i + len] = p - q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = 0.0f;
    for (uint i = t; i < width; i += 256) m = max(m, fabs(v[i]));
    m = simd_max(m);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = 0.0f;
    for (uint i = 0; i < 8; i++) m = max(m, red[i]);
    const float st = max(m / 127.0f, 1e-30f), inv = 1.0f / st;
    for (uint i = t; i < width / 4; i += 256)
        out[i] = char4(clamp(rint(float4(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3]) * inv), -127.0f, 127.0f));
    return st;
}

// x' = blockwise H512 (signs * x) of `width` columns of a row (at most 6656) as codes, and their step: everything between stays in
// threadgroup memory. 256 threads.
inline float rotate_piece(
    device const bfloat* x, device const char* signs, device char4* out, uint width, threadgroup float* v, threadgroup float* red,
    uint t, uint sg, uint lane) {
    for (uint i = t; i < width; i += 256) v[i] = float(x[i]) * float(signs[i]);
    return rotate_loaded(out, width, v, red, t, sg, lane);
}

// ---- the input of the products: codes [m][k], steps [piece][m]. Grid (256 * pieces, m), threadgroup 256.
kernel void muse_trellis_rotate(
    device const bfloat* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device char* xq [[buffer(2)]],
    device float* steps [[buffer(3)]],
    constant TDims& d [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[PIECE * 128];
    threadgroup float red[8];
    const uint first = tg.x * PIECE * 128, width = min(d.k - first, PIECE * 128);
    const ulong at = (ulong)tg.y * d.k + first;
    const float st = rotate_piece(x + at, signs + first, (device char4*)(xq + at), width, v, red, t, sg, lane);
    if (t == 0) steps[tg.x * d.m + tg.y] = st;
}

// ---- embedding: row `ids[tok]` of the 8-bit matrix (rows1: `[row][segment][32 words]`) to bf16: the values of the row
// (CB[state] * scale), blockwise H512, times the signs, rounded to bf16; then the model's weight-less RMS norm (d.pad != 0:
// the raw row, which is what the draft model embeds). One threadgroup (256 threads) per token.
kernel void muse_trellis_embed(
    device const uint* ids [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const char* signs [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant TDims& d [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tok [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[512];
    threadgroup float tmp[8];
    const uint row = ids[tok], segs = d.k / 128;
    const float sc = scale[row];
    float ss = 0.0f;
    for (uint b = 0; b < d.k / 512; b++) {
        for (uint i = t; i < 512; i += 256) {
            const uint col = b * 512 + i, g = col / 128, tt = col % 128;
            device const uint* sw = W + ((ulong)row * segs + g) * 32;
            const uint p = 8 * tt;  // (t + 1) 1024 / 128 - 8
            const ulong v = ulong(sw[p >> 5]) | (ulong(sw[((p >> 5) + 1) & 31]) << 32);
            buf[i] = cb<1>(uint(v >> (p & 31)) & 0xFFFFu) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint len = 1; len < 512; len <<= 1) {
            const uint i = (t / len) * 2 * len + t % len;
            const float a = buf[i], c = buf[i + len];
            buf[i] = a + c;
            buf[i + len] = a - c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = t; i < 512; i += 256) {
            const bfloat v = bfloat(buf[i] * float(signs[b * 512 + i]));
            out[(ulong)tok * d.k + b * 512 + i] = v;
            ss += float(v) * float(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (d.pad != 0) return;
    float tot = simd_sum(ss);
    if (lane == 0) tmp[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0.0f;
    for (uint i = 0; i < 8; i++) all += tmp[i];
    const float inv = 1.0f / sqrt(all / float(d.k) + eps);
    for (uint b = 0; b < d.k / 512; b++)
        for (uint i = t; i < 512; i += 256) {
            const ulong at = (ulong)tok * d.k + b * 512 + i;
            out[at] = bfloat(float(out[at]) * inv);
        }
}
