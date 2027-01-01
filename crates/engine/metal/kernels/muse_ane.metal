// Muse Glimmer 1.5 kernels: the GPU's part of a prompt pass whose weight products run on the Neural Engine (src/ane.rs,
// src/model/ane_pass.rs). Compiled after muse_trellis.metal (its codebook and segment helpers) with
//   ROWS the rows of the pass's graphs.
// The Neural Engine multiplies INT8 rows by INT8 weights and leaves, for a piece [n outputs], two fp16 halves [ROWS][n] (ANE_XW) or [n][ROWS] holding
// 2^-18 of the integer sum over the first and the second half of the inputs. These kernels decode the weights, rotate and quantize
// the inputs, add the halves and apply the scales.

constant constexpr float SUM = 262144.0f;

struct DecDims {
    uint row0;     // first row of the matrix
    uint seg0;     // first segment (128 columns) of a row
    uint segs;     // segments per row of the matrix
    uint take;     // segments per row of the piece
    uint width;    // outputs in the whole graph
};

// rows row0.. and segments seg0.. of a trellis or BCQ matrix as INT8 rows [rows][take * 128]. A lane takes a row.
// Grid (rows, take), threadgroup 32 wide.
template <uint NB>
kernel void ane_decode(
    device const uint* W [[buffer(0)]],
    device uint4* out [[buffer(1)]],
    constant DecDims& d [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]) {
    uint w[word_count<NB>()];
    load_segment<NB>(W, d.row0 + id.x, d.seg0 + id.y, d.segs, w);
#if ANE_XW
    // Adjacent lanes write adjacent outputs of each input column.
    device uchar* dst = reinterpret_cast<device uchar*>(out) + id.x + id.y * 128 * d.width;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 128; t += 4) {
        const uchar4 c = as_type<uchar4>(codes4<NB>(w, t));
        for (uint j = 0; j < 4; j++) dst[(t + j) * d.width] = c[j];
    }
#else
    device uint4* o = out + ((ulong)id.x * d.take + id.y) * 8;
    _Pragma("clang loop unroll(full)")
    for (uint t = 0; t < 128; t += 16)
        o[t / 16] = uint4(codes4<NB>(w, t), codes4<NB>(w, t + 4), codes4<NB>(w, t + 8), codes4<NB>(w, t + 12));
#endif
}

#define ANE_DECODE(NAME, NB)                                     \
    template [[host_name("muse_ane_decode_" #NAME)]] kernel void ane_decode<NB>( \
        device const uint*, device uint4*, constant DecDims&, uint2);
ANE_DECODE(192, 192)
ANE_DECODE(256, 256)
ANE_DECODE(320, 320)
ANE_DECODE(384, 384)
ANE_DECODE(448, 448)
ANE_DECODE(512, 512)
ANE_DECODE(640, 640)
// BCQ segments by their word count (muse_trellis.metal)
ANE_DECODE(7, 7)
ANE_DECODE(9, 9)
ANE_DECODE(11, 11)
ANE_DECODE(14, 14)
// TCQ segments by format name
ANE_DECODE(t4_1_5, 38)
ANE_DECODE(t4_1_75, 39)
ANE_DECODE(t4_2, 40)
ANE_DECODE(t4_2_25, 41)
ANE_DECODE(t4_2_5, 42)
ANE_DECODE(t4_2_75, 43)
ANE_DECODE(n3f_3, 44)
ANE_DECODE(n3f2_3_5, 46)
ANE_DECODE(n3f2_4, 48)

struct RotDims {
    uint k;      // columns of x
    uint first;  // first column of the piece
    uint width;  // its columns (a multiple of 512, at most 6656)
};

// the codes of `width` columns of every row of x as rows of their own, and the steps. Grid (256, rows), threadgroup 256.
kernel void muse_ane_rotate(
    device const bfloat* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device float* steps [[buffer(2)]],
    device char4* out [[buffer(3)]],
    constant RotDims& d [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[PIECE * 128];
    threadgroup float red[8];
    const float st = rotate_piece(
        x + (ulong)tg.y * d.k + d.first, signs + d.first, out + (ulong)tg.y * (d.width / 4), d.width, v, red, t, sg, lane);
    if (t == 0) steps[tg.y] = st;
}

// Dims of muse_ops.metal's norms: k the columns of a row.
struct RowDims {
    uint m;
    uint n;
    uint k;
    uint pad;
};

// a sum over the threadgroup of 256 threads in the order of tg_sum (muse_ops.metal), so that a norm here gives its bits
inline float row_sum(float v, threadgroup float* tmp, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < 8; i++) s += tmp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// muse_rms_norm of a row of x, then muse_ane_rotate of the whole normalized row (d.k columns, one piece): the same bits, without
// the normalized row in memory. Grid (256, rows), threadgroup 256.
kernel void muse_ane_norm_rotate(
    device const bfloat* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const char* signs [[buffer(2)]],
    device float* steps [[buffer(3)]],
    device char4* out [[buffer(4)]],
    constant RowDims& d [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[PIECE * 128];
    threadgroup float red[8];
    device const bfloat* xr = x + (ulong)tg.y * d.k;
    float ss = 0.0f;
    for (uint c = t; c < d.k; c += 256) {
        const float a = float(xr[c]);
        ss += a * a;
    }
    const float inv = 1.0f / sqrt(row_sum(ss, red, sg, lane) / float(d.k) + eps);
    for (uint c = t; c < d.k; c += 256) v[c] = float(bfloat(float(xr[c]) * inv * w[c])) * float(signs[c]);
    const float st = rotate_loaded(out + (ulong)tg.y * (d.k / 4), d.k, v, red, t, sg, lane);
    if (t == 0) steps[tg.y] = st;
}

// muse_norm_add (h += bf16(norm(a) * wa)), then muse_ane_norm_rotate of the new row of h with w: the same bits, without the
// normalized row in memory and with h read once. Grid (256, rows), threadgroup 256.
kernel void muse_ane_norm_add_rotate(
    device const bfloat* a [[buffer(0)]],
    device const float* wa [[buffer(1)]],
    device bfloat* h [[buffer(2)]],
    device const float* w [[buffer(3)]],
    device const char* signs [[buffer(4)]],
    device float* steps [[buffer(5)]],
    device char4* out [[buffer(6)]],
    constant RowDims& d [[buffer(7)]],
    constant float& add_eps [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float v[PIECE * 128];
    threadgroup float red[8];
    const ulong row = (ulong)tg.y * d.k;
    device const bfloat* ar = a + row;
    device bfloat* hr = h + row;
    float ss = 0.0f;
    for (uint c = t; c < d.k; c += 256) {
        const float x = float(ar[c]);
        ss += x * x;
    }
    const float ia = 1.0f / sqrt(row_sum(ss, red, sg, lane) / float(d.k) + add_eps);
    float sh = 0.0f;
    for (uint c = t; c < d.k; c += 256) {
        const float n = float(bfloat(float(ar[c]) * ia * wa[c]));
        const float y = float(bfloat(float(hr[c]) + n));
        hr[c] = bfloat(y);
        v[c] = y;
        sh += y * y;
    }
    const float inv = 1.0f / sqrt(row_sum(sh, red, sg, lane) / float(d.k) + eps);
    for (uint c = t; c < d.k; c += 256) v[c] = float(bfloat(v[c] * inv * w[c])) * float(signs[c]);
    const float st = rotate_loaded(out + (ulong)tg.y * (d.k / 4), d.k, v, red, t, sg, lane);
    if (t == 0) steps[tg.y] = st;
}

// outputs 4 n4.. of rows 4 t4.. of a piece: the integer sums, r[row][output]
inline float4x4 ane_sums(device const half4* a, device const half4* b, uint n4, uint t4, uint width) {
    float4x4 r;
    for (uint i = 0; i < 4; i++) {
#if ANE_XW
        const ulong at = (ulong)(t4 * 4 + i) * (width / 4) + n4;
#else
        const ulong at = (ulong)(n4 * 4 + i) * (ROWS / 4) + t4;
#endif
        r[i] = (float4(a[at]) + float4(b[at])) * SUM;
    }
    return ANE_XW ? r : transpose(r);
}

struct OutDims {
    uint from;    // first output of the matrix in the piece
    uint to;      // where the outputs go: first column of the result
    uint stride;  // columns of the result
    uint width;   // outputs of the graph
};

// a matrix with its result complete in one piece: y[row][output] = sum * scale. Grid (n / 4, rows / 4)
kernel void muse_ane_store(
    device const half4* a [[buffer(0)]],
    device const half4* b [[buffer(1)]],
    device const float4* xs [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device bfloat4* out [[buffer(4)]],
    constant OutDims& d [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]) {
    const float4x4 r = ane_sums(a, b, d.from / 4 + id.x, id.y, d.width);
    const float4 x = xs[id.y] * UNIT, sc = scale[id.x];
    for (uint i = 0; i < 4; i++) out[((ulong)(id.y * 4 + i) * d.stride + d.to) / 4 + id.x] = bfloat4(r[i] * sc * x[i]);
}

// the ffn's activation for the outputs `to`.. of gate and up: silu(gate) * up
kernel void muse_ane_gate(
    device const half4* g0 [[buffer(0)]],
    device const half4* g1 [[buffer(1)]],
    device const half4* u0 [[buffer(2)]],
    device const half4* u1 [[buffer(3)]],
    device const float4* xs [[buffer(4)]],
    device const float4* gs [[buffer(5)]],
    device const float4* us [[buffer(6)]],
    device bfloat4* out [[buffer(7)]],
    constant OutDims& d [[buffer(8)]],
    uint2 id [[thread_position_in_grid]]) {
    const float4x4 g = ane_sums(g0, g1, id.x, id.y, d.width), u = ane_sums(u0, u1, id.x, id.y, d.width);
    const uint at = d.to / 4 + id.x;
    const float4 x = xs[id.y] * UNIT;
    for (uint i = 0; i < 4; i++) {
        const float4 v = g[i] * gs[at] * x[i];
        out[(ulong)(id.y * 4 + i) * (d.stride / 4) + at] = bfloat4(v / (1.0f + exp(-v)) * u[i] * us[at] * x[i]);
    }
}

// a matrix whose inputs are cut into pieces: each joins the running sum, the last writes the result. d.from: 1 = the first
// piece, 2 = the last
kernel void muse_ane_add(
    device const half4* a [[buffer(0)]],
    device const half4* b [[buffer(1)]],
    device const float4* xs [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device bfloat4* out [[buffer(4)]],
    constant OutDims& d [[buffer(5)]],
    device float4* acc [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
    const float4x4 r = ane_sums(a, b, id.x, id.y, d.width);
    for (uint i = 0; i < 4; i++) {
        const ulong at = (ulong)(id.y * 4 + i) * (d.stride / 4) + id.x;
        const float4 v = r[i] * xs[id.y][i] + (d.from == 1 ? float4(0.0f) : acc[at]);
        if (d.from == 2) out[at] = bfloat4(v * scale[id.x] * UNIT);
        else acc[at] = v;
    }
}
