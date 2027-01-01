// Compiled after muse_trellis.metal.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Rotate only inside an integer sum. Keep steps and floating-point joins in piece order.
// Use 4 quarter-phases (step = 13 for 52-segment 6656-wide pieces, 8 for 32-segment 4096-wide pieces):
// breaks DRAM channel camping while keeping 4x L1/L2 activation cache sharing (step 5 was 15-50% slower in orig layout).
// Every BCQ and TCQ format (NB < 64, rows of words) and trellis segments of 384 bits and more rotate; smaller trellis ones do not.
// `first`, `end`: the range of segments the simdgroup walks (a whole piece, or a part of one when a piece is split).
template <uint NB>
inline uint segment_index(uint index, uint first, uint end, uint rg) {
    if constexpr (NB >= 192 && NB < 384) return index;
    const uint start = max(first, index / PIECE * PIECE);
    const uint segs = min(PIECE, end - start);
    const uint step = (segs % 4 == 0) ? (segs / 4) : 13;
    const uint g0 = (rg * step) % segs;
    uint g = g0 + (index - start);
    if (g >= segs) g -= segs;
    return start + g;
}

// The tile row of a lane in uint4: 8 (128 bytes, the 32 and 64-token loops) or TILE16 (the 16-token loop). Measured on the
// M5 with v5-balanced: rows of 144 bytes make the 16-token products 4 to 11 % faster at 1 to 16 rows (o unchanged), the same
// rows in the 64-token loop 12 % slower (down). The values in the tile are the same; only the address of a row changes.
constant constexpr uint TILE16 = 9;

template <uint NB, uint ROW = 8, bool SW = true>
inline void unpack_segment(device const uint* W, threadgroup uint4* Ws, constant TDims& d, uint n0, uint g, uint lane) {
    uint v[word_count<NB>()];
    load_segment<NB>(W, n0 + lane, g, d.k / 128, v);
    threadgroup uint4* o = Ws + lane * ROW;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 128; t += 16)
        o[t / 16] = uint4(codes4<NB, SW>(v, t), codes4<NB, SW>(v, t + 4), codes4<NB, SW>(v, t + 8), codes4<NB, SW>(v, t + 12));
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
    tensor<threadgroup int8_t, E, tensor_inline> w((threadgroup int8_t*)Ws, E(128, 32), S{1, int(TILE16 * 16)});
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
    for (uint index = first; index < end; index++) {
        const uint g = segment_index<NB>(index, first, end, n0 / 32);
        unpack_segment<NB, TILE16>(W, Ws, d, n0, g, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = x.template slice<128, 16>(int(g * 128), 0);
        op.run(a, b, c);
        if ((index + 1) % PIECE == 0 || index + 1 == end) {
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
    threadgroup uint4 buf[2 * 32 * TILE16];
    const uint n0 = (tg.x * 2 + sg) * 32, m0 = tg.y * 16;
    float acc[16] = {};
    ushort mi[16], ni[16];
    multiply<NB>(xq, W, buf + sg * 32 * TILE16, d, n0, m0, 0, d.k / 128, lane, mi, ni, [&](uint p, thread const int* sum) {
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

// up to 16 tokens and a W of several pieces, or of few rows: the pieces side by side, each split into `d.pad` (S, at least 1)
// ranges of segments (a W of few rows gives the GPU too few threadgroups otherwise). The whole sums of the ranges go to `sums`
// [piece * S + range][16][n]; trellis_join adds the S whole sums of a piece and gives the bits of trellis_product.
// Grid (n, pieces * S), threadgroup 64.
template <uint NB>
kernel void trellis_piece(
    device const char* xq [[buffer(0)]],
    device const uint* W [[buffer(1)]],
    device int* sums [[buffer(2)]],
    constant TDims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 buf[2 * 32 * TILE16];
    const uint parts = max(d.pad, 1u), p = tg.y / parts, part = tg.y % parts;
    const uint piece_first = p * PIECE, piece_end = min(piece_first + PIECE, d.k / 128);
    const uint chunk = (piece_end - piece_first + parts - 1) / parts;
    const uint first = min(piece_first + part * chunk, piece_end), end = min(first + chunk, piece_end);
    const uint n0 = (tg.x * 2 + sg) * 32;
    device int* out = sums + (ulong)tg.y * 16 * d.n;
    if (first == end) {
        for (uint i = lane; i < 16 * 32; i += 32) out[(ulong)(i / 32) * d.n + n0 + i % 32] = 0;
        return;
    }
    ushort mi[16], ni[16];
    multiply<NB>(xq, W, buf + sg * 32 * TILE16, d, n0, 0, first, end, lane, mi, ni, [&](uint, thread const int* sum) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < 16; i++) out[(ulong)mi[i] * d.n + n0 + ni[i]] = sum[i];
    });
}

// Larger batches reuse the same 4 KiB of weights for 32 tokens, or for 64 (`TWO`: two tiles of 32 tokens, the second from
// m0 + 32, each with its own sums). Look up coordinates only at piece boundaries, so neither indices nor a floating-point
// accumulator for a single piece span the segment loop. piece(p, sums, first token of the sums) gets the whole sums of a piece.
// The sums are integers, so a token gets the same sums in a tile of 32 or of 64.
template <uint NB, bool SINGLE_PIECE, bool TWO, typename F>
inline void multiply32(
    device const char* xq, device const uint* W, threadgroup uint4* Ws, constant TDims& d, uint n0, uint m0,
    uint first, uint end, uint lane, F piece) {
    using E = dextents<int32_t, 2>;
    using S = metal::array<int32_t, 2>;
    tensor<device int8_t, E, tensor_inline> x((device int8_t*)xq + (ulong)m0 * d.k, E(int(d.k), TWO ? 64 : 32), S{1, int(d.k)});
    tensor<threadgroup int8_t, E, tensor_inline> w((threadgroup int8_t*)Ws, E(128, 32), S{1, 128});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto b = w.template slice<128, 32>(0, 0);
    using A = decltype(x.template slice<128, 32>(0, 0));
    auto c = op.template get_destination_cooperative_tensor<A, decltype(b), int32_t>();
    auto c2 = op.template get_destination_cooperative_tensor<A, decltype(b), int32_t>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < 32; i++) {
        c[i] = 0;
        if (TWO) c2[i] = 0;
    }

    for (uint index = first; index < end; index++) {
        const uint g = segment_index<NB>(index, first, end, n0 / 32);
        // product64_many (TWO, several pieces) decodes T4 with SW = false: the same bytes, measured faster there
        unpack_segment<NB, 8, !(TWO && !SINGLE_PIECE)>(W, Ws, d, n0, g, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = x.template slice<128, 32>(int(g * 128), 0);
        op.run(a, b, c);
        if constexpr (TWO) {
            auto a2 = x.template slice<128, 32>(int(g * 128), 32);
            op.run(a2, b, c2);
        }
        if (!SINGLE_PIECE) {
            if ((index + 1) % PIECE == 0 || index + 1 == end) {
                piece(g / PIECE, c, 0u);
                if constexpr (TWO) piece(g / PIECE, c2, 32u);
                _Pragma("clang loop unroll(full)")
                for (uint16_t i = 0; i < 32; i++) {
                    c[i] = 0;
                    if (TWO) c2[i] = 0;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SINGLE_PIECE) {
        piece(first / PIECE, c, 0u);
        if constexpr (TWO) piece(first / PIECE, c2, 32u);
    }
}

// 32 tokens a threadgroup row, or 64 (`TWO`). Grid (n, ceil(m / tokens)), threadgroup 64.
template <uint NB, typename O, bool SINGLE, bool TWO>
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
    const uint n0 = (tg.x * 2 + sg) * 32, m0 = tg.y * (TWO ? 64 : 32);
    float acc[TWO ? 64 : 32] = {};
    multiply32<NB, SINGLE, TWO>(xq, W, buf + sg * 256, d, n0, m0, 0, d.k / 128, lane,
        [&](uint p, thread auto& c, uint mo) {
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < 32; i++) {
                const auto q = c.get_multidimensional_index(i);
                const uint r = n0 + ushort(q[0]);
                const uint m = m0 + mo + ushort(q[1]);
                if (m < d.m) {
                    thread float& a = acc[mo + i];
                    const float value = fma(float(c[i]), steps[p * d.m + m], SINGLE ? 0.0f : a);
                    if (!SINGLE) a = value;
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
    multiply32<NB, true, false>(xq, W, buf + sg * 256, d, n0, 0, first, min(first + PIECE, d.k / 128), lane,
        [&](uint p, thread auto& c, uint) {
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
    const uint stride = d.m <= 16 ? 16 : 32, parts = max(d.pad, 1u);
    float acc = 0.0f;
    for (uint p = 0; p * PIECE * 128 < d.k; p++) {
        // the whole sums of the piece's ranges (integers: their order does not matter)
        int sum = 0;
        for (uint r = 0; r < parts; r++) sum += sums[((ulong)(p * parts + r) * stride + id.y) * d.n + id.x];
        acc = fma(float(sum), steps[p * d.m + id.y], acc);
    }
    out[(ulong)id.y * d.n + id.x] = O(acc * scale[id.x] * UNIT);
}
template [[host_name("muse_trellis_join_bf16_nax")]] kernel void trellis_join<bfloat>(
    device const int*, device const float*, device const float*, device bfloat*, constant TDims&, uint2);
template [[host_name("muse_trellis_join_f32_nax")]] kernel void trellis_join<float>(
    device const int*, device const float*, device const float*, device float*, constant TDims&, uint2);

#define PRODUCT_T(FAMILY, NAME, NB, O, T)                                                                                          \
    template [[host_name("muse_" #FAMILY "_product_" #NAME "_" #T "_nax")]] kernel void trellis_product<NB, O>(                        \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_" #FAMILY "_product32_" #NAME "_" #T "_nax")]] kernel void trellis_product32<NB, O, true, false>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_" #FAMILY "_product32_many_" #NAME "_" #T "_nax")]] kernel void trellis_product32<NB, O, false, false>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_" #FAMILY "_product64_" #NAME "_" #T "_nax")]] kernel void trellis_product32<NB, O, true, true>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_" #FAMILY "_product64_many_" #NAME "_" #T "_nax")]] kernel void trellis_product32<NB, O, false, true>( \
        device const char*, device const float*, device const uint*, device const float*, device O*, constant TDims&, uint2, uint, uint);
#define PRODUCTS(FAMILY, NAME, NB)                                                                                                  \
    PRODUCT_T(FAMILY, NAME, NB, bfloat, bf16)                                                                                      \
    PRODUCT_T(FAMILY, NAME, NB, float, f32)                                                                                        \
    template [[host_name("muse_" #FAMILY "_piece_" #NAME "_nax")]] kernel void trellis_piece<NB>(                                      \
        device const char*, device const uint*, device int*, constant TDims&, uint2, uint, uint); \
    template [[host_name("muse_" #FAMILY "_piece32_" #NAME "_nax")]] kernel void trellis_piece32<NB>(                                      \
        device const char*, device const uint*, device int*, constant TDims&, uint2, uint, uint);
PRODUCTS(trellis, 192, 192)
PRODUCTS(trellis, 256, 256)
PRODUCTS(trellis, 320, 320)
PRODUCTS(trellis, 384, 384)
PRODUCTS(trellis, 448, 448)
PRODUCTS(trellis, 512, 512)
PRODUCTS(trellis, 640, 640)
PRODUCTS(trellis, 1024, 1024)
PRODUCTS(bcq, 7, 7)
PRODUCTS(bcq, 9, 9)
PRODUCTS(bcq, 11, 11)
PRODUCTS(bcq, 14, 14)
// TCQ segments by format name (key 32 + NW, muse_trellis.metal)
PRODUCTS(tcq, t4_1_5, 38)
PRODUCTS(tcq, t4_1_75, 39)
PRODUCTS(tcq, t4_2, 40)
PRODUCTS(tcq, t4_2_25, 41)
PRODUCTS(tcq, t4_2_5, 42)
PRODUCTS(tcq, t4_2_75, 43)
PRODUCTS(tcq, n3f_3, 44)
PRODUCTS(tcq, n3f2_3_5, 46)
PRODUCTS(tcq, n3f2_4, 48)
