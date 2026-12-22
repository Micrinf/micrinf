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
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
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

// the codes of states t .. t + 3, one per byte
template <uint NB>
inline uint codes4(thread const uint* w, uint t) {
    return as_type<uint>(uchar4(ushort4(
        biased(value<NB>(w, t)), biased(value<NB>(w, t + 1)), biased(value<NB>(w, t + 2)), biased(value<NB>(w, t + 3)))));
}

// The words of segment g of row `row` of a matrix with `segs` segments per row.
template <uint NB>
inline void load_segment(device const uint* W, uint row, uint g, uint segs, thread uint* w) {
    constexpr uint NW = NB / 32;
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
kernel void muse_trellis_rotate_nax(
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

template <uint NB>
inline void unpack_segment(device const uint* W, threadgroup uint4* Ws, constant TDims& d, uint n0, uint g, uint lane) {
    uint v[NB / 32];
    load_segment<NB>(W, n0 + lane, g, d.k / 128, v);
    threadgroup uint4* o = Ws + lane * 8;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 128; t += 16)
        o[t / 16] = uint4(codes4<NB>(v, t), codes4<NB>(v, t + 4), codes4<NB>(v, t + 8), codes4<NB>(v, t + 12));
}

// ---- the product, 16 tokens per threadgroup on the matrix units: a simdgroup takes 32 rows of W, a lane unpacks the 128 codes of its
// row of a segment, then the segment is multiplied. One small buffer per simdgroup: many are in flight, and while some unpack others
// multiply (a second buffer, unpacked ahead, made this 1.3 times slower). `first`, `end`: the segments; piece(p, sums) gets the whole sums of every
// piece of PIECE segments.
template <uint NB, typename F>
inline void multiply(
    device const char* xq, device const uint* W, threadgroup uint4* Ws, constant TDims& d, uint n0, uint m0, uint first, uint end,
    uint lane, thread ushort* mi, thread ushort* ni, F piece) {
    using E = dextents<int32_t, 2>;
    using S = metal::array<int32_t, 2>;
    tensor<device int8_t, E, tensor_inline> x((device int8_t*)xq + (ulong)m0 * d.k, E(int(d.k), 16), S{1, int(d.k)});
    tensor<threadgroup int8_t, E, tensor_inline> w((threadgroup int8_t*)Ws, E(128, 32), S{1, 128});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto b = w.template slice<128, 32>(0, 0);
    using A = decltype(x.template slice<128, 16>(0, 0));
    auto c = op.template get_destination_cooperative_tensor<A, decltype(b), int32_t>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 16; i++) {
        const auto q = c.get_multidimensional_index(i);
        ni[i] = ushort(q[0]);
        mi[i] = ushort(q[1]);
        c[i] = 0;
    }
    for (uint g = first; g < end; g++) {
        unpack_segment<NB>(W, Ws, d, n0, g, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = x.template slice<128, 16>(int(g * 128), 0);
        op.run(a, b, c);
        if ((g + 1) % PIECE == 0 || g + 1 == end) {
            int sum[16];
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < 16; i++) {
                sum[i] = c[i];
                c[i] = 0;
            }
            piece(g / PIECE, sum);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// all columns of W. Grid (n, ceil(m / 16)), threadgroup 64.
template <uint NB, typename O>
kernel void trellis_product(
    device const char* xq [[buffer(0)]],
    device const float* steps [[buffer(1)]],
    device const uint* W [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device O* out [[buffer(4)]],
    constant TDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 buf[2 * 32 * 8];
    const uint n0 = (tg.x * 2 + sg) * 32, m0 = tg.y * 16;
    float acc[16] = {};
    ushort mi[16], ni[16];
    multiply<NB>(xq, W, buf + sg * 256, d, n0, m0, 0, d.k / 128, lane, mi, ni, [&](uint p, thread const int* sum) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 16; i++)
            if (m0 + mi[i] < d.m) acc[i] = fma(float(sum[i]), steps[p * d.m + m0 + mi[i]], acc[i]);
    });
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 16; i++) {
        const uint m = m0 + mi[i], r = n0 + ni[i];
        if (m < d.m) out[(ulong)m * d.n + r] = O(acc[i] * scale[r] * UNIT);
    }
}

// up to 16 tokens and a W of several pieces: the pieces side by side (a W of few rows gives the GPU too few threadgroups otherwise), their whole
// sums to `sums` [piece][16][n], joined by trellis_join to the bits of trellis_product. Grid (n, pieces), threadgroup 64.
template <uint NB>
kernel void trellis_piece(
    device const char* xq [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device int* sums [[buffer(2)]],
    constant TDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 buf[2 * 32 * 8];
    const uint n0 = (tg.x * 2 + sg) * 32, first = tg.y * PIECE;
    ushort mi[16], ni[16];
    multiply<NB>(xq, W, buf + sg * 256, d, n0, 0, first, min(first + PIECE, d.k / 128), lane, mi, ni, [&](uint p, thread const int* sum) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 16; i++) sums[((ulong)p * 16 + mi[i]) * d.n + n0 + ni[i]] = sum[i];
    });
}

// Larger batches reuse the same 4 KiB of weights for 32 tokens. Look up coordinates only at piece
// boundaries, so neither indices nor a floating-point accumulator for a single piece span the segment loop.
template <uint NB, bool SINGLE_PIECE, typename F>
inline void multiply32(
    device const char* xq, device const uint* W, threadgroup uint4* Ws, constant TDims& d, uint n0, uint m0,
    uint first, uint end, uint lane, F piece) {
    using E = dextents<int32_t, 2>;
    using S = metal::array<int32_t, 2>;
    tensor<device int8_t, E, tensor_inline> x((device int8_t*)xq + (ulong)m0 * d.k, E(int(d.k), 32), S{1, int(d.k)});
    tensor<threadgroup int8_t, E, tensor_inline> w((threadgroup int8_t*)Ws, E(128, 32), S{1, 128});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto b = w.template slice<128, 32>(0, 0);
    using A = decltype(x.template slice<128, 32>(0, 0));
    auto c = op.template get_destination_cooperative_tensor<A, decltype(b), int32_t>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32; i++) c[i] = 0;

    for (uint g = first; g < end; g++) {
        unpack_segment<NB>(W, Ws, d, n0, g, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = x.template slice<128, 32>(int(g * 128), 0);
        op.run(a, b, c);
        if (!SINGLE_PIECE) {
            if ((g + 1) % PIECE == 0 || g + 1 == end) {
                piece(g / PIECE, c);
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < 32; i++) c[i] = 0;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SINGLE_PIECE) {
        piece(first / PIECE, c);
    }
}

template <uint NB, typename O, bool SINGLE>
kernel void trellis_product32(
    device const char* xq [[buffer(0)]],
    device const float* steps [[buffer(1)]],
    device const uint* W [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device O* out [[buffer(4)]],
    constant TDims& d [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 buf[2 * 32 * 8];
    const uint n0 = (tg.x * 2 + sg) * 32, m0 = tg.y * 32;
    float acc[32] = {};
    multiply32<NB, SINGLE>(xq, W, buf + sg * 256, d, n0, m0, 0, d.k / 128, lane,
        [&](uint p, thread auto& c) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < 32; i++) {
                const auto q = c.get_multidimensional_index(i);
                const uint r = n0 + ushort(q[0]);
                const uint m = m0 + ushort(q[1]);
                if (m < d.m) {
                    const float value = fma(float(c[i]), steps[p * d.m + m], SINGLE ? 0.0f : acc[i]);
                    if (!SINGLE) acc[i] = value;
                    if (SINGLE || (p + 1) * PIECE * 128 >= d.k)
                        out[(ulong)m * d.n + r] = O(value * scale[r] * UNIT);
                }
            }
        });
}

template <uint NB>
kernel void trellis_piece32(
    device const char* xq [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device int* sums [[buffer(2)]],
    constant TDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 buf[2 * 32 * 8];
    const uint n0 = (tg.x * 2 + sg) * 32, first = tg.y * PIECE;
    multiply32<NB, true>(xq, W, buf + sg * 256, d, n0, 0, first, min(first + PIECE, d.k / 128), lane,
        [&](uint p, thread auto& c) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < 32; i++) {
                const auto q = c.get_multidimensional_index(i);
                const uint r = n0 + ushort(q[0]);
                const uint m = ushort(q[1]);
                if (m < d.m) sums[((ulong)p * 32 + m) * d.n + r] = c[i];
            }
        });
}

template <typename O>
kernel void trellis_join(
    device const int* sums [[buffer(0)]],
    device const float* steps [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device O* out [[buffer(3)]],
    constant TDims& d [[buffer(4)]],
    uint2 id [[thread_position_in_grid]]) {
    const uint stride = d.m <= 16 ? 16 : 32;
    float acc = 0.0f;
    for (uint p = 0; p * PIECE * 128 < d.k; p++)
        acc = fma(float(sums[((ulong)p * stride + id.y) * d.n + id.x]), steps[p * d.m + id.y], acc);
    out[(ulong)id.y * d.n + id.x] = O(acc * scale[id.x] * UNIT);
}
template [[host_name("muse_trellis_join_bf16_nax")]] kernel void trellis_join<bfloat>(
    device const int*, device const float*, device const float*, device bfloat*, constant TDims&, uint2);
template [[host_name("muse_trellis_join_f32_nax")]] kernel void trellis_join<float>(
    device const int*, device const float*, device const float*, device float*, constant TDims&, uint2);

#define TRELLIS_T(NB, O, T)                                                                                          \
    template [[host_name("muse_trellis_product_" #NB "_" #T "_nax")]] kernel void trellis_product<NB, O>(                        \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_trellis_product32_" #NB "_" #T "_nax")]] kernel void trellis_product32<NB, O, true>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_trellis_product32_many_" #NB "_" #T "_nax")]] kernel void trellis_product32<NB, O, false>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint);
#define TRELLIS(NB)                                                                                                  \
    TRELLIS_T(NB, bfloat, bf16)                                                                                      \
    TRELLIS_T(NB, float, f32)                                                                                        \
    template [[host_name("muse_trellis_piece_" #NB "_nax")]] kernel void trellis_piece<NB>(                                      \
        device const char*, device const uint*, device int*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_trellis_piece32_" #NB "_nax")]] kernel void trellis_piece32<NB>(                                      \
        device const char*, device const uint*, device int*, constant TDims&, uint2, uint, uint);
TRELLIS(192)
TRELLIS(256)
TRELLIS(320)
TRELLIS(384)
TRELLIS(448)
TRELLIS(512)
TRELLIS(640)
TRELLIS(1024)

// ---- embedding: row `ids[tok]` of the 8-bit matrix (rows1: `[row][segment][32 words]`) to bf16: the values of the row
// (CB[state] * scale), blockwise H512, times the signs, rounded to bf16; then the model's weight-less RMS norm (d.pad != 0:
// the raw row, which is what the draft model embeds). One threadgroup (256 threads) per token.
kernel void muse_trellis_embed_nax(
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
