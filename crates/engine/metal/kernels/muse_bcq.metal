// Compiled after muse_trellis.metal on Macs without matrix units.
// One thread per output. Keep the same integer pieces and sequence of FMAs as the matrix products.
template <uint NB, typename O>
kernel void scalar_product(
    device const char4* x [[buffer(0)]],
    device const float* steps [[buffer(1)]],
    device const uint* W [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device O* out [[buffer(4)]],
    constant TDims& d [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]) {
    float acc = 0;
    int sum = 0;
    for (uint g = 0; g < d.k / 128; g++) {
        uint w[word_count<NB>()];
        load_segment<NB>(W, id.x, g, d.k / 128, w);
        for (uint t = 0; t < 128; t += 4) {
            const int4 a = int4(x[((ulong)id.y * d.k + g * 128 + t) / 4]);
            const int4 v = a * int4(as_type<char4>(codes4<NB>(w, t)));
            sum += v.x + v.y + v.z + v.w;
        }
        if ((g + 1) % PIECE == 0 || g + 1 == d.k / 128) {
            acc = fma(float(sum), steps[g / PIECE * d.m + id.y], acc);
            sum = 0;
        }
    }
    out[(ulong)id.y * d.n + id.x] = O(acc * scale[id.x] * UNIT);
}

#define SCALAR(NAME, NB) \
    template [[host_name("muse_bcq_rows_" #NAME "_bf16")]] kernel void scalar_product<NB, bfloat>( \
        device const char4*, device const float*, device const uint*, device const float*, device bfloat*, constant TDims&, uint2); \
    template [[host_name("muse_bcq_rows_" #NAME "_f32")]] kernel void scalar_product<NB, float>( \
        device const char4*, device const float*, device const uint*, device const float*, device float*, constant TDims&, uint2);
SCALAR(7, 7)
SCALAR(9, 9)
SCALAR(11, 11)
SCALAR(14, 14)
SCALAR(192, 192)
SCALAR(256, 256)
SCALAR(320, 320)
SCALAR(384, 384)
SCALAR(448, 448)
SCALAR(512, 512)
SCALAR(640, 640)
SCALAR(1024, 1024)
SCALAR(t4_1_5, 38)
SCALAR(t4_1_75, 39)
SCALAR(t4_2, 40)
SCALAR(t4_2_25, 41)
SCALAR(t4_2_5, 42)
SCALAR(t4_2_75, 43)
SCALAR(n3f_3, 44)
SCALAR(n3f2_3_5, 46)
SCALAR(n3f2_4, 48)
