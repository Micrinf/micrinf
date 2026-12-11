// CPU Viterbi for the n-gram trellis converter (tools/ngram-trellis/convert.py): MSE-optimal paths through the 16-bit
// right-shift bitshift trellis, k bits per step, one segment per row (every state is a valid start).
//   state_t = (symbol_t << (16 - k)) | (state_{t-1} >> k), value_t = cb[state_t]
// G = 2^(16-k) groups; B_t[g] = min cost of a path whose state at t is (g << k) | l for some l. The predecessors of
// (g << k) | l at t + 1 are the states of group ((g << k) | l) & (G - 1), so
//   B_t[g] = min_l (w_t - cb[(g << k) | l])^2 + B_{t-1}[((g mod 2^(16-2k)) << k) | l]
// The forward pass keeps every B_t (N x G floats per thread); the back-trace recomputes the argmin of each step.
// Exported: ngv_encode(w [n][N] targets (in codebook units), n, N, k, cb [65536], states out [n][N], threads) -> 0 / -1
#include <float.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// min_l (w - c[l])^2 + p[l] over L values (L a multiple of 16 when NEON is used, else any)
static inline float min_cost(float w, float const* c, float const* p, int L)
{
#if defined(__aarch64__)
    if (L >= 16)
    {
        float32x4_t const wv = vdupq_n_f32(w);
        float32x4_t m0 = vdupq_n_f32(FLT_MAX), m1 = m0, m2 = m0, m3 = m0;
        for (int l = 0; l < L; l += 16)
        {
            float32x4_t d0 = vsubq_f32(wv, vld1q_f32(c + l));
            float32x4_t d1 = vsubq_f32(wv, vld1q_f32(c + l + 4));
            float32x4_t d2 = vsubq_f32(wv, vld1q_f32(c + l + 8));
            float32x4_t d3 = vsubq_f32(wv, vld1q_f32(c + l + 12));
            m0 = vminq_f32(m0, vfmaq_f32(vld1q_f32(p + l), d0, d0));
            m1 = vminq_f32(m1, vfmaq_f32(vld1q_f32(p + l + 4), d1, d1));
            m2 = vminq_f32(m2, vfmaq_f32(vld1q_f32(p + l + 8), d2, d2));
            m3 = vminq_f32(m3, vfmaq_f32(vld1q_f32(p + l + 12), d3, d3));
        }
        return vminvq_f32(vminq_f32(vminq_f32(m0, m1), vminq_f32(m2, m3)));
    }
#endif
    float m = FLT_MAX;
    for (int l = 0; l < L; ++l)
    {
        float d = w - c[l];
        float e = d * d + p[l];
        m = e < m ? e : m;
    }
    return m;
}

static void encode_one(float const* w, int N, int k, float const* cb, float const* zeros, float* hist, uint16_t* out)
{
    int const G = 1 << (16 - k), L = 1 << k, M = G - 1, G0m = (1 << (16 - 2 * k)) - 1;
    for (int g = 0; g < G; ++g) hist[g] = min_cost(w[0], cb + (g << k), zeros, L);
    for (int t = 1; t < N - 1; ++t)
    {
        float const* bp = hist + (size_t) (t - 1) * G;
        float* bn = hist + (size_t) t * G;
        float const wt = w[t];
        for (int g = 0; g < G; ++g) bn[g] = min_cost(wt, cb + (g << k), bp + ((g & G0m) << k), L);
    }
    // last step: every state, cost (w - cb[s])^2 + B_{N-2}[s & M]
    float const* bl = hist + (size_t) (N - 2) * G;
    float best = FLT_MAX;
    int s = 0;
    for (int x = 0; x < 65536; ++x)
    {
        float d = w[N - 1] - cb[x];
        float e = d * d + bl[x & M];
        if (e < best) best = e, s = x;
    }
    out[N - 1] = (uint16_t) s;
    for (int t = N - 1; t >= 1; --t)
    {
        int const base = (s & M) << k;   // states (base | l) at t - 1
        float const* bp = t >= 2 ? hist + (size_t) (t - 2) * G : zeros;
        float const wt = w[t - 1];
        float be = FLT_MAX;
        int bl2 = 0;
        for (int l = 0; l < L; ++l)
        {
            int const x = base | l;
            float d = wt - cb[x];
            float e = d * d + (t >= 2 ? bp[x & M] : 0.f);
            if (e < be) be = e, bl2 = l;
        }
        s = base | bl2;
        out[t - 1] = (uint16_t) s;
    }
}

struct job
{
    float const* w;
    int64_t n;
    int N, k, tid, threads;
    float const* cb;
    uint16_t* out;
    int err;
};

static void* worker(void* a)
{
    struct job* j = (struct job*) a;
    int const G = 1 << (16 - j->k);
    float* hist = (float*) malloc(sizeof(float) * (size_t) G * (size_t) j->N);
    float* zeros = (float*) calloc((size_t) 1 << j->k, sizeof(float));
    if (!hist || !zeros)
    {
        j->err = 1;
        free(hist);
        free(zeros);
        return 0;
    }
    for (int64_t r = j->tid; r < j->n; r += j->threads)
        encode_one(j->w + r * j->N, j->N, j->k, j->cb, zeros, hist, j->out + r * j->N);
    free(hist);
    free(zeros);
    return 0;
}

int ngv_encode(float const* w, int64_t n, int N, int k, float const* cb, uint16_t* out, int threads)
{
    if (k < 1 || k > 8 || N < 2 || threads < 1) return -1;
    struct job* js = (struct job*) calloc((size_t) threads, sizeof(struct job));
    pthread_t* th = (pthread_t*) calloc((size_t) threads, sizeof(pthread_t));
    if (!js || !th) return -1;
    for (int i = 0; i < threads; ++i)
    {
        js[i] = (struct job){w, n, N, k, i, threads, cb, out, 0};
        pthread_create(&th[i], 0, worker, &js[i]);
    }
    int err = 0;
    for (int i = 0; i < threads; ++i)
    {
        pthread_join(th[i], 0);
        err |= js[i].err;
    }
    free(js);
    free(th);
    return err ? -1 : 0;
}
