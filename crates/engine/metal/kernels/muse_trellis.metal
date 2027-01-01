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

// BCQ segments. Template keys below 32 are the words of a segment (NW), trellis keys are bit counts. A segment of 128
// weights is the CW words of the coded low bit-planes (the core), then the free planes; weight i sits in byte lane i % 4
// of output word i / 4, block b = i / 8. A weight's level is z = c0 + 2 c1 + 4 f (h8: z = c0 + 2 f) and its code
// K + W0 c0 + W1 c1 + WF f - 128 (the radix map; a uniform map of spacing s is W0 = s, W1 = 2s, WF = 4s). The packer
// encodes with the same tables.
//   h8   (CW 2): c0 in [8,4,4], four information bits per block at bit 8j + b % 8 of word b / 8
//   r16  (CW 3): c0 = one coset bit per 16 weights; c1 in RM(2,4) = (u | u ^ v), u in [8,7,2] (words 0..1), v in [8,4,4] (word 2)
//   bw16 (CW 5): c0 in RM(1,4) = (u | u ^ v), u in [8,4,4] (word 4), v the 16th bit of c1's word; c1 in [16,15,2] (words 0..3)
// Free planes after the core (output word o = i / 4): F1 one bit at 8j + o % 8 of word o / 8; F2 two bits at 8j + 2 (o % 4)
// of word o / 4; F3 = F2, then F1 from word 8.
enum BcqCore : uint { BCQ_H8 = 0, BCQ_R16 = 1, BCQ_BW16 = 2 };
template <uint NW> struct Bcq;
template <> struct Bcq<7> { enum : uint { CORE = BCQ_R16, CW = 3, F = 1, K = 2, W0 = 36, W1 = 72, WF = 144 }; };   // r16_1_u
template <> struct Bcq<9> { enum : uint { CORE = BCQ_BW16, CW = 5, F = 1, K = 20, W0 = 35, W1 = 65, WF = 115 }; }; // bw16_1_x1
template <> struct Bcq<11> { enum : uint { CORE = BCQ_R16, CW = 3, F = 2, K = 26, W0 = 24, W1 = 60, WF = 40 }; };  // r16_2_x1
template <> struct Bcq<14> { enum : uint { CORE = BCQ_H8, CW = 2, F = 3, K = 4, W0 = 65, W1 = 0, WF = 26 }; };     // h8_3_x1

// TCQ segments (Muse v5: T4 and TF, keys 32 + NW). An 18-bit window of the segment's cyclic bit stream at bit
// p = (t + 4) NB / 128 - NB / 128 (NB the bits of the trellis words) gives the four codes of weights t .. t + 3 at once
// (V = 4): h0 = s M0 + A0, h1 = s M1 + A1, byte lanes of their masked fields summed (Irwin-Hall), biased by 128.
//   T4  (NW 6 .. 11, 1.5 .. 2.75 bits per weight): the 7-bit fields of h0 and rotl(h1, 16), + 1 (-127 .. 127)
//   N3F (NW 12, 3.0): 8 trellis words (2.0) and one free plane F1 after them: the nibbles h0, h0 >> 4, rotl(h1, 16), -22,
//                     then +-4 by the free bit of the weight (output word o = t / 4: bit 8j + o % 8 of word 8 + o / 8)
//   N3F2 (NW 14 and 16, 3.5 and 4.0): 6 or 8 trellis words and one F2 plane (two bits r at 8j + 2 (o % 4) of word
//                     NWT + o / 4): the same nibble sum - 22 + (2 r - 3) d with d = 4 or 2
template <uint K> constexpr bool is_bcq() { return K < 32; }
template <uint K> constexpr bool is_tcq() { return K >= 32 && K < 64; }
template <uint NB> constexpr uint word_count() { return NB < 32 ? NB : NB < 64 ? NB - 32 : NB / 32; }
template <uint K> struct Tcq;
template <> struct Tcq<38> { enum : uint { NWT = 6, F = 0, DSH = 0 }; };   // t4_1.5
template <> struct Tcq<39> { enum : uint { NWT = 7, F = 0, DSH = 0 }; };   // t4_1.75
template <> struct Tcq<40> { enum : uint { NWT = 8, F = 0, DSH = 0 }; };   // t4_2
template <> struct Tcq<41> { enum : uint { NWT = 9, F = 0, DSH = 0 }; };   // t4_2.25
template <> struct Tcq<42> { enum : uint { NWT = 10, F = 0, DSH = 0 }; };  // t4_2.5
template <> struct Tcq<43> { enum : uint { NWT = 11, F = 0, DSH = 0 }; };  // t4_2.75
template <> struct Tcq<44> { enum : uint { NWT = 8, F = 1, DSH = 3 }; };   // n3f_3
template <> struct Tcq<46> { enum : uint { NWT = 6, F = 2, DSH = 3 }; };   // n3f2_3.5
template <> struct Tcq<48> { enum : uint { NWT = 8, F = 2, DSH = 2 }; };   // n3f2_4

// The 18 bits of the cyclic stream of `NWT` words from bit p (`p` < 32 NWT).
template <uint NWT>
inline uint window18(thread const uint* w, uint p) {
    const uint wi = p >> 5, sh = p & 31;
    const ulong v = as_type<ulong>(uint2(w[wi], w[wi + 1 < NWT ? wi + 1 : 0]));
    return uint(v >> sh) & 0x3FFFFu;
}

// Four byte lanes at once. [8,4,4] extends four information bits by XOR with their parity.
constant constexpr uint ONES = 0x01010101u;
inline uint parity4(uint x) { return ((x * ONES) >> 24) & 1u; }
inline uint hamming(uint info, bool second) {
    return second ? info ^ (parity4(info) * ONES) : info;
}

// The core planes c0, c1 of the four weights of half `second` of block b.
template <uint CORE>
inline void bcq_core(thread const uint* w, uint b, bool second, thread uint& c0, thread uint& c1) {
    if constexpr (CORE == BCQ_H8) {
        c0 = hamming((w[b / 8] >> (b & 7)) & ONES, second);
        c1 = 0;
    } else if constexpr (CORE == BCQ_R16) {
        // u of a pair of blocks: A lanes at bit 2 (k % 4), B lanes one higher; B's lane 3 holds the coset bit and u's
        // eighth coordinate is the parity of the other seven.
        const uint k = b / 2, raw = w[k / 4] >> (2 * (k & 3));
        const uint a = raw & ONES, low = (raw >> 1) & 0x00010101u;
        const uint u = second ? low | (parity4(a ^ low) << 24) : a;
        const uint v = (b & 1) ? hamming((w[2] >> k) & ONES, second) : 0;
        c0 = ((raw >> 25) & 1) * ONES;
        c1 = u ^ v;
    } else {
        // the 16 raw bits of c1 of a pair of blocks; the 16th is v of c0 and c1's 16th coordinate is the parity of 15
        const uint k = b / 2, raw = w[k / 2] >> (4 * (k & 1));
        const uint r0a = raw & ONES, r0b = (raw >> 1) & ONES, r1a = (raw >> 2) & ONES, r1b = (raw >> 3) & ONES;
        const uint low = r1b & 0x00FFFFFFu, info = hamming((w[4] >> k) & ONES, second);
        if (b & 1) {
            c0 = info ^ ((r1b >> 24) * ONES);
            c1 = second ? low | (parity4(r0a ^ r0b ^ r1a ^ low) << 24) : r1a;
        } else {
            c0 = info;
            c1 = second ? r0b : r0a;
        }
    }
}

// The free planes of output word o, one level index per byte.
template <uint F>
inline uint bcq_free(thread const uint* f, uint o) {
    if constexpr (F == 1) return (f[o / 8] >> (o & 7)) & ONES;
    const uint two = (f[o / 4] >> (2 * (o & 3))) & 0x03030303u;
    if constexpr (F == 2) return two;
    return two | (((f[8 + o / 8] >> (o & 7)) & ONES) << 2);
}

template <uint NW>
inline uint bcq_codes(thread const uint* w, uint t) {
    using B = Bcq<NW>;
    uint c0, c1;
    bcq_core<B::CORE>(w, t / 8, (t & 4) != 0, c0, c1);
    const uint f = bcq_free<B::F>(w + B::CW, t / 4);
    // Every lane stays within 1..255, so the sum cannot carry into the next; biased by 128, then read as signed bytes.
    return (B::K * ONES + c0 * B::W0 + c1 * B::W1 + f * B::WF) ^ 0x80808080u;
}

// SW (T4 only): true reads the T4 bytes as ((h0 | 0x80) - (127 - b)) with the rotation by 16 as a swap of halves; false
// as (h0 & 0x7F) + (b & 0x7F) + 1 with a rotate. The bytes are the same. The 64-row kernel of several pieces
// (product64_many) keeps SW = false: there the swap form was 9 to 13 % slower on the M5 (down, 64 rows).
template <uint K, bool SW = true>
inline uint tcq_codes(thread const uint* w, uint t) {
    using T = Tcq<K>;
    constexpr uint NB = T::NWT * 32;
    const uint s = window18<T::NWT>(w, (t + 4) * NB / 128 - NB / 128);
    const uint h0 = s * 2654435761u + 0x7F4A7C15u, h1 = as_type<uint>(as_type<ushort2>(s * 2246822519u + 0x165667B1u).yx);
    if constexpr (T::F == 0) {
        if constexpr (!SW) return ((h0 & 0x7F7F7F7Fu) + (rotate(s * 2246822519u + 0x165667B1u, 16u) & 0x7F7F7F7Fu) + ONES) ^ 0x80808080u;
        const uint hn = as_type<uint>(as_type<ushort2>(s * 2048144777u + 0xE9A9984Eu).yx);
        return ((h0 | 0x80808080u) - (hn & 0x7F7F7F7Fu)) ^ 0x80808080u;
    } else {
        const uint x = (h0 & 0x0F0F0F0Fu) + ((h0 >> 4) & 0x0F0F0F0Fu) + (h1 & 0x0F0F0F0Fu);
        const uint o = t / 4;
        // the free bits of the four weights moved to bit DSH of their lanes (2 d = 1 << DSH)
        uint r;
        if constexpr (T::F == 1) {
            const uint sh = o & 7, rw = w[T::NWT + o / 8];
            r = (sh <= T::DSH ? rw << (T::DSH - sh) : rw >> (sh - T::DSH)) & (ONES << T::DSH);
        } else {
            const uint at = 2 * (o & 3), rw = w[T::NWT + o / 4];
            r = (T::DSH >= at ? rw << (T::DSH - at) : rw >> (at - T::DSH)) & (0x03030303u << T::DSH);
        }
        constexpr uint d = 1u << (T::DSH - 1);
        constexpr uint c = 128u - 22u - ((1u << T::F) - 1u) * d;
        return (x + r + c * ONES) ^ 0x80808080u;
    }
}

// the codes of states t .. t + 3, one per byte
template <uint NB, bool SW = true>
inline uint codes4(thread const uint* w, uint t) {
    if constexpr (is_bcq<NB>()) return bcq_codes<NB>(w, t);
    else if constexpr (is_tcq<NB>()) return tcq_codes<NB, SW>(w, t);
    else return as_type<uint>(uchar4(ushort4(
        biased(value<NB>(w, t)), biased(value<NB>(w, t + 1)), biased(value<NB>(w, t + 2)), biased(value<NB>(w, t + 3)))));
}

// The words of segment g of row `row` of a matrix with `segs` segments per row.
template <uint NB>
inline void load_segment(device const uint* W, uint row, uint g, uint segs, thread uint* w) {
    constexpr uint NW = word_count<NB>();
    if constexpr (NB < 64) {
        // BCQ and TCQ matrices are stored [row / 32][segment][row % 32][word]: a lane reads its row's words in a run.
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
