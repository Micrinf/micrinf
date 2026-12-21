// Muse Glimmer 1.5 kernels: the linear layers of plain bf16 weights (the draft's convolution kernels and selector
// projection). Sizes are not baked in: every kernel gets them in a small `Dims` buffer.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Dims {
    uint m;      // rows of x (tokens)
    uint n;      // output columns (rows of W)
    uint k;      // input width
    uint pad;
};

// ---- plain bf16 weights (the draft's convolution kernels and selector projection): the same pattern, 4 rows per
// simdgroup, up to MB tokens per pass; k a multiple of 256
template <typename O, int MB>
kernel void linear_bf16_rows(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device O* out [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 2 + sg) * 4;
    const uint m0 = tg.y * MB;
    float acc[MB][4];
    for (int m = 0; m < MB; m++)
        for (int r = 0; r < 4; r++) acc[m][r] = 0.0f;
    for (uint kb = lane * 8; kb < d.k; kb += 256) {
        float xv[MB][8];
        for (int m = 0; m < MB; m++) {
            const uint mm = min(m0 + m, d.m - 1);
            for (int i = 0; i < 8; i++) xv[m][i] = float(x[mm * d.k + kb + i]);
        }
        for (int r = 0; r < 4; r++) {
            device const bfloat* p = w + (ulong)(row0 + r) * d.k + kb;
            float wv[8];
            for (int i = 0; i < 8; i++) wv[i] = float(p[i]);
            for (int m = 0; m < MB; m++)
                for (int i = 0; i < 8; i++) acc[m][r] += xv[m][i] * wv[i];
        }
    }
    for (int m = 0; m < MB; m++)
        for (int r = 0; r < 4; r++) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0 && m0 + m < d.m) out[(m0 + m) * d.n + row0 + r] = O(v);
        }
}
#define BF16ROWS(O, OT, MB) \
    template [[host_name("muse_linear_bf16_rows_" #OT "_" #MB)]] kernel void linear_bf16_rows<O, MB>( \
        device const bfloat*, device const bfloat*, device O*, constant Dims&, uint2, uint, uint);
BF16ROWS(bfloat, bf16, 4)
BF16ROWS(float, f32, 4)
