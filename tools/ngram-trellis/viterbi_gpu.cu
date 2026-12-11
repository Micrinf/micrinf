// GPU Viterbi for the n-gram trellis converter (tools/ngram-trellis/convert.py --backend gpu): the same trellis and
// cost as viterbi.c (16-bit right-shift trellis, k = 4..7 bits per step, one segment per row), all steps of a row in
// one block with the path costs in shared memory. The argmin of each step rides in the low k mantissa bits of the
// cost, so near-ties may resolve differently from the CPU encoder (the paths are equally good to ~1e-6).
//   state_{t+1} = (state_t >> k) | (b << (16 - k)); G = 2^(16-k) groups, best_t[g] = min_l cost_t((g << k) | l)
//   best_{t+1}[g] = min_l best_t[((g << k) | l) & (G - 1)] + (w_{t+1} - CB[(g << k) | l])^2
// ((g << k) | l) & (G - 1) = ((g mod G0) << k) | l with G0 = 2^(16-2k), so thread (g0, part) of 256 handles the
// G / 256 groups g0 + G0 j of its part and reads the shared predecessor costs from shared memory, stored low-bits
// major (group q at (q mod 2^k) * G0 + q >> k) so the lanes of a warp, which differ in g0, hit distinct banks.
// Back pointers: one byte per group and step.
// Exported (host pointers; allocates and frees its device memory per call):
//   ngv_gpu_encode(w [n][N] float targets in codebook-RMS units, n, N, k, cb [65536] FP16 bits (raw codebook),
//                  cb_rms, states out [n][N] uint16, batch rows per launch) -> 0, or the CUDA error code
//   ngv_gpu_release(): cudaDeviceReset (gives the GPU memory back between holds of a shared GPU)
// Build: nvcc -O3 -arch=sm_110a (or sm_86, ...) -shared -Xcompiler -fPIC -o libngv_gpu.so viterbi_gpu.cu
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int kThreads = 256;

template <int K>
__global__ void __launch_bounds__(kThreads) vit6(float const* __restrict__ w, __half const* __restrict__ cb, float cbRms,
    uint8_t* __restrict__ bp, uint16_t* __restrict__ states, int B, int N)
{
    constexpr int G = 1 << (16 - K);
    constexpr int G0 = 1 << (16 - 2 * K);
    constexpr int PARTS = kThreads / G0;
    constexpr int JJ = (1 << K) / PARTS;   // groups per thread = G / 256
    constexpr unsigned MASK = (1u << K) - 1;
    extern __shared__ float smem[];
    float* cost = smem;                    // [2][G]
    float* targets = smem + 2 * G;         // [N]
    int const seq = blockIdx.x;
    int const t0 = threadIdx.x;
    int const g0 = t0 % G0;
    int const part = t0 / G0;
    for (int i = t0; i < N; i += kThreads) targets[i] = w[size_t(seq) * N + i] * cbRms;
    __syncthreads();
    int cur = 0;
    for (int t = 0; t < N; ++t)
    {
        float const wt = targets[t];
        float const* prev = cost + cur * G + g0;   // predecessor (g0 << K) | l sits at l * G0 + g0
        float* next = cost + (cur ^ 1) * G;
        uint8_t* dst = bp + (size_t(seq) * N + t) * G;
        if constexpr (K <= 6)
        {
            // The 2^K predecessor costs of g0 serve all JJ groups of this thread: load them once per step.
            float p[1 << K];
#pragma unroll
            for (int l = 0; l < (1 << K); ++l) p[l] = t == 0 ? 0.f : prev[l * G0];
#pragma unroll
            for (int jj = 0; jj < JJ; ++jj)
            {
                int const g = g0 + G0 * (part * JJ + jj);
                uint4 const* c4 = reinterpret_cast<uint4 const*>(cb + (g << K));
                unsigned m = 0xFFFFFFFFu;
#pragma unroll
                for (int q = 0; q < (1 << K) / 8; ++q)
                {
                    uint4 const u = __ldg(c4 + q);
                    unsigned const words[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int h = 0; h < 4; ++h)
                    {
                        float2 const f = __half22float2(*reinterpret_cast<__half2 const*>(&words[h]));
                        int const l = 8 * q + 2 * h;
                        float const d0 = wt - f.x, d1 = wt - f.y;
                        m = min(m, (__float_as_uint(fmaf(d0, d0, p[l])) & ~MASK) | unsigned(l));
                        m = min(m, (__float_as_uint(fmaf(d1, d1, p[l + 1])) & ~MASK) | unsigned(l + 1));
                    }
                }
                next[(g & MASK) * G0 + (g >> K)] = __uint_as_float(m & ~MASK);
                dst[g] = uint8_t(m & MASK);
            }
        }
        else
        {
    #pragma unroll
            for (int jj = 0; jj < JJ; ++jj)
            {
                int const j = part * JJ + jj;
                int const g = g0 + G0 * j;
                __half const* c = cb + (g << K);
                unsigned m = 0xFFFFFFFFu;
    #pragma unroll 8
                for (int l = 0; l < (1 << K); ++l)
                {
                    float const d = wt - __half2float(__ldg(c + l));
                    float const p = t == 0 ? 0.f : prev[l * G0];
                    float const v = fmaf(d, d, p);
                    m = min(m, (__float_as_uint(v) & ~MASK) | unsigned(l));
                }
                next[(g & MASK) * G0 + (g >> K)] = __uint_as_float(m & ~MASK);
                dst[g] = uint8_t(m & MASK);
            }
        }
        cur ^= 1;
        __syncthreads();
    }
    // Final group: argmin over the G best costs (ties: lowest g), then the traceback by thread 0.
    __shared__ unsigned long long keys[kThreads / 32];
    float const* c = cost + cur * G;
    unsigned long long best = ~0ull;
    for (int q = t0; q < G; q += kThreads)
    {
        unsigned const g = (unsigned(q % G0) << K) | unsigned(q / G0);
        best = min(best, (static_cast<unsigned long long>(__float_as_uint(c[q])) << 32) | g);
    }
    for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xFFFFFFFFu, best, o));
    if ((t0 & 31) == 0) keys[t0 >> 5] = best;
    __syncthreads();
    if (t0 == 0)
    {
        for (int i = 1; i < kThreads / 32; ++i) best = min(best, keys[i]);
        unsigned g = unsigned(best & 0xFFFFFFFFu);
        size_t const base = size_t(seq) * N;
        unsigned st = (g << K) | bp[(base + N - 1) * G + g];
        states[base + N - 1] = uint16_t(st);
        for (int t = N - 1; t > 0; --t)
        {
            unsigned const gg = st & (G - 1);
            st = (gg << K) | bp[(base + t - 1) * G + gg];
            states[base + t - 1] = uint16_t(st);
        }
    }
}

template <int K>
void launch(float const* w, __half const* cb, float cbRms, uint8_t* bp, uint16_t* states, int B, int N)
{
    size_t const shared = size_t(2 * (1 << (16 - K)) + N) * sizeof(float);
    cudaFuncSetAttribute(vit6<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared));
    vit6<K><<<B, kThreads, shared>>>(w, cb, cbRms, bp, states, B, N);
}
}  // namespace

static void vit6_run(int k, float const* w, __half const* cb, float cbRms, uint8_t* bp, uint16_t* states, int B, int N)
{
    if (k == 4) launch<4>(w, cb, cbRms, bp, states, B, N);
    else if (k == 5) launch<5>(w, cb, cbRms, bp, states, B, N);
    else if (k == 6) launch<6>(w, cb, cbRms, bp, states, B, N);
    else if (k == 7) launch<7>(w, cb, cbRms, bp, states, B, N);
}

extern "C" int ngv_gpu_encode(float const* w, long long n, int N, int k, unsigned short const* cbBits, float cbRms,
    unsigned short* states, int batch)
{
    if (k < 4 || k > 7 || N < 2 || batch < 1) return -1;
    size_t const G = size_t(1) << (16 - k);
    float* dw = nullptr;
    __half* dcb = nullptr;
    uint8_t* dbp = nullptr;
    uint16_t* dst = nullptr;
    cudaError_t e = cudaMalloc(&dcb, 65536 * sizeof(__half));
    if (!e) e = cudaMalloc(&dw, size_t(batch) * N * sizeof(float));
    if (!e) e = cudaMalloc(&dbp, size_t(batch) * N * G);
    if (!e) e = cudaMalloc(&dst, size_t(batch) * N * sizeof(uint16_t));
    if (!e) e = cudaMemcpy(dcb, cbBits, 65536 * sizeof(__half), cudaMemcpyHostToDevice);
    for (long long b0 = 0; !e && b0 < n; b0 += batch)
    {
        int const nb = int(n - b0 < batch ? n - b0 : batch);
        e = cudaMemcpy(dw, w + b0 * N, size_t(nb) * N * sizeof(float), cudaMemcpyHostToDevice);
        if (!e) vit6_run(k, dw, dcb, cbRms, dbp, dst, nb, N);
        if (!e) e = cudaGetLastError();
        if (!e) e = cudaMemcpy(states + b0 * N, dst, size_t(nb) * N * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(dw);
    cudaFree(dcb);
    cudaFree(dbp);
    cudaFree(dst);
    return int(e);
}

extern "C" void ngv_gpu_release()
{
    cudaDeviceReset();
}
