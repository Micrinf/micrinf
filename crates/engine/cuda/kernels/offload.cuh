// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
// Offload strategy (discrete GPUs with less VRAM than the expert store): the records live in pinned, device-mapped host
// memory; each layer keeps LRU pools of VRAM slots per record format. Residency is kept on the device and updated by
// off_plan, one warp per pass, so a decode step stays one CUDA graph:
//   hit           the expert has a slot: its kernels read VRAM
//   PCIe miss     the kernels read the host record over PCIe and copy it into a victim slot as they go
//                 (read-through admission: the record crosses the bus once)
//   CPU miss      the rarely routed misses (at most cpuBudget per pass) are computed by the host's CPU workers from
//                 host memory; only the activation and the output row cross the bus. Records left in the file
//                 (pinned-memory budget) always run there
// Misses are split so that both sides finish together at the given rates (bytes / GB/s), least frequently routed
// experts to the CPU first, as they are not admitted.
struct OffLayer
{
    unsigned long long* base;       // [256] address the kernels read (slot or host view): the layer's expert table
    const unsigned long long* host; // [256] device view of the pinned record
    const unsigned long long* hrec; // [256] host address of the record (CPU workers)
    const int* fmt;                 // [256]
    int* slot;                      // [256] slot in the format's pool, -1 none, -2 permanently resident
    unsigned* freq;                 // [256] times routed
    int* owner[tr::kFORMATS];                 // per format: [slots] expert in the slot or -1
    unsigned* stamp[tr::kFORMATS];            // per format: [slots] clock of the last use
    unsigned long long pool[tr::kFORMATS];    // per format: slot memory
    long long slotBytes[tr::kFORMATS];
    int slots[tr::kFORMATS];
    float cpuRate[tr::kFORMATS];              // CPU throughput of a format relative to cpuGBps (trellis: compute-bound)
    unsigned* clock;
    const int* active;              // [kFORMATS] slots in use per class (elastic pools: the tail may be released)
    const int* cls;                 // [256] slot class of each expert (formats 0..6 = classes 0..6; fmt2 by size)
};
struct OffItem
{
    unsigned long long record; // host address
    int format;
    int token;                 // input row
    int pair;                  // output row of cpuOut
    float weight;
};
constexpr int OFF_MAX_PAIRS = 32;
struct OffJob
{
    int sequence; // written last
    int count;
    int pad[2];
    OffItem items[OFF_MAX_PAIRS];
};
struct OffPlanP
{
    OffLayer L;
    const int* idx;    // [pairs] routed experts
    int pairs;
    int topk;
    const half* hidden; // MoE input rows [hrows][2048] (device)
    int hrows;
    unsigned long long* src; // [pairs] outputs
    unsigned long long* dst;
    int* cpu;
    OffJob* job;     // host-mapped (device view)
    half* hout;      // host-mapped [hrows][2048]
    int* seq;        // device: last published job sequence
    int* expected;   // device: sequence the combine waits for
    unsigned long long* stats; // device [6] or null: passes, pairs, CPU pairs, admitted, unadmitted, PCIe bytes
    int cpuBudget;
    float cpuGBps;
    float pcieGBps;
    int lfu;        // victim choice: 0 least recently used, 1 least frequently routed (ties: least recent)
};
KERNEL void __launch_bounds__(32) off_plan(OffPlanP p)
{
    PDL_START();
    const OffLayer& L = p.L;
    __shared__ int experts[OFF_MAX_PAIRS];
    __shared__ int misses[OFF_MAX_PAIRS];
    __shared__ unsigned missFreq[OFF_MAX_PAIRS];
    // per routed pair, loaded by its lane at once: expert, its slot, its routing count (after this pass's counts)
    __shared__ int pairExpert[OFF_MAX_PAIRS], pairSlot[OFF_MAX_PAIRS];
    __shared__ unsigned pairFreq[OFF_MAX_PAIRS];
    __shared__ int distinct, missCount, cpuCount;
    __shared__ unsigned clock;
    const int lane = threadIdx.x;
    for (int k = lane; k < p.pairs; k += 32)
    {
        const int e = p.idx[k];
        atomicAdd(&L.freq[e], 1u);
        pairExpert[k] = e;
        p.src[k] = L.base[e];
        p.dst[k] = 0ull;
        p.cpu[k] = 0;
    }
    __syncwarp();
    for (int k = lane; k < p.pairs; k += 32)
    {
        const int e = pairExpert[k];
        pairSlot[k] = L.slot[e];
        pairFreq[k] = __ldcg(&L.freq[e]);
    }
    __syncwarp();
    // (one lane walks the pairs in order through shared memory: the global loads above were issued by all lanes at
    // once instead of one dependent round trip per pair)
    if (lane == 0)
    {
        clock = ++*L.clock;
        distinct = 0;
        missCount = 0;
        cpuCount = 0;
        for (int k = 0; k < p.pairs; ++k)
        {
            const int e = pairExpert[k];
            bool seen = false;
            for (int i = 0; i < distinct; ++i)
                seen |= experts[i] == e;
            if (seen)
                continue;
            experts[distinct++] = e;
            const int s = pairSlot[k];
            if (s == -2)
                continue;
            if (s >= 0)
            {
                L.stamp[L.cls[e]][s] = clock;
                continue;
            }
            const unsigned fe = pairFreq[k];
            int j = missCount++;
            while (j > 0 && missFreq[j - 1] > fe)
            {
                misses[j] = misses[j - 1];
                missFreq[j] = missFreq[j - 1];
                --j;
            }
            misses[j] = e;
            missFreq[j] = fe;
        }
    }
    __syncwarp();
    float cpuTime = 0.0f, gpuTime = 0.0f;
    int onCpuCount = 0;
    unsigned long long admitted = 0, unadmitted = 0, bytesRead = 0;
    for (int m = 0; m < missCount; ++m)
    {
        const int e = misses[m];
        const int f = L.cls[e];
        const float bytes = float(L.slotBytes[f] > 0 ? L.slotBytes[f] : L.slotBytes[1] > 0 ? L.slotBytes[1] : 2.0e6f);
        const float rate = p.cpuGBps * (L.cpuRate[f] > 0.0f ? L.cpuRate[f] : 1.0f);
        // records left in the file (no device view) can only run on the CPU, beyond the budget
        const bool cold = L.host[e] == 0ull;
        const bool onCpu = L.hrec[e] != 0ull
            && (cold || (onCpuCount < p.cpuBudget && cpuTime + bytes / rate <= gpuTime + bytes / p.pcieGBps));
        unsigned long long d = 0ull;
        if (onCpu)
        {
            cpuTime += bytes / rate;
            ++onCpuCount;
        }
        else
        {
            gpuTime += bytes / p.pcieGBps;
            const int usable = L.active[f];
            if (usable > 0)
            {
                // least recently used slot whose expert is not routed in this pass (empty slots first)
                unsigned long long best = ~0ull;
                int victim = -1;
                for (int s = lane; s < usable; s += 32)
                {
                    const int owner = L.owner[f][s];
                    bool inPass = false;
                    for (int i = 0; i < distinct && owner >= 0; ++i)
                        inPass |= experts[i] == owner;
                    const unsigned age = owner < 0 ? 0u : L.stamp[f][s];
                    const unsigned long long key = p.lfu != 0 && owner >= 0
                        ? ((unsigned long long) __ldcg(&L.freq[owner]) << 32) | age
                        : (unsigned long long) age;
                    if (!inPass && key < best)
                    {
                        best = key;
                        victim = s;
                    }
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    const unsigned long long ob = __shfl_xor_sync(0xffffffffu, best, o);
                    const int ov = __shfl_xor_sync(0xffffffffu, victim, o);
                    if (ob < best || (ob == best && ov >= 0 && (victim < 0 || ov < victim)))
                    {
                        best = ob;
                        victim = ov;
                    }
                }
                if (victim >= 0)
                {
                    d = L.pool[f] + (unsigned long long)victim * (unsigned long long)L.slotBytes[f];
                    if (lane == 0)
                    {
                        const int owner = L.owner[f][victim];
                        if (owner >= 0)
                        {
                            L.slot[owner] = -1;
                            L.base[owner] = L.host[owner];
                        }
                        L.owner[f][victim] = e;
                        L.stamp[f][victim] = clock;
                        L.slot[e] = victim;
                        L.base[e] = d; // later passes read the slot; this pass reads host memory and fills it
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0)
        {
            for (int k = 0; k < p.pairs; ++k)
            {
                if (pairExpert[k] != e)
                    continue;
                if (onCpu)
                {
                    p.cpu[k] = 1;
                    OffItem it;
                    it.record = L.hrec[e];
                    it.format = L.fmt[e]; // the record format (the CPU decodes its parts)
                    it.token = k / p.topk;
                    it.pair = k;
                    it.weight = 1.0f;
                    p.job->items[cpuCount++] = it;
                }
                else
                {
                    p.src[k] = L.host[e];
                    p.dst[k] = d;
                    if (d != 0ull)
                        ++admitted;
                    else
                        ++unadmitted;
                    bytesRead += (unsigned long long)(L.slotBytes[f] > 0 ? L.slotBytes[f] : 0);
                    d = 0ull; // one row admits; duplicates (multi-row passes) read the host record
                }
            }
        }
        __syncwarp();
    }
    if (lane == 0)
    {
        p.job->count = cpuCount;
        if (p.stats != nullptr)
        {
            p.stats[0] += 1;
            p.stats[1] += p.pairs;
            p.stats[2] += cpuCount;
            p.stats[3] += admitted;
            p.stats[4] += unadmitted;
            p.stats[5] += bytesRead;
        }
    }
    __syncwarp();
    if (cpuCount == 0)
        return;
    // activations to the host for the CPU workers, then ring the job
    const int n8 = p.hrows * 2048 / 8;
    for (int i = lane; i < n8; i += 32)
        reinterpret_cast<uint4*>(p.hout)[i] = reinterpret_cast<const uint4*>(p.hidden)[i];
    __threadfence_system();
    __syncwarp();
    if (lane == 0)
    {
        const int s = ++*p.seq;
        *p.expected = s;
        __threadfence_system();
        *reinterpret_cast<volatile int*>(&p.job->sequence) = s;
    }
}

// Elastic pools: before slots [from, to) of format f are released, their experts go back to their host records.
struct OffEvictP
{
    OffLayer L;
    int f;
    int from;
    int to;
};
KERNEL void __launch_bounds__(256) off_evict(OffEvictP p)
{
    PDL_START();
    for (int s = p.from + threadIdx.x; s < p.to; s += blockDim.x)
    {
        const int o = p.L.owner[p.f][s];
        if (o >= 0)
        {
            p.L.slot[o] = -1;
            p.L.base[o] = p.L.host[o];
            p.L.owner[p.f][s] = -1;
        }
    }
}

// ------------------------------------------------------------------------------------------------ next-layer prefetch
// While layer L computes, the experts layer L + 1 will probably route to are copied into its slots over PCIe: the router
// of L + 1 applied to the input of layer L (the residual stream changes little between neighbouring layers: about 64 % of
// the top 8 are right, 80 % of the top 16). off_pf_plan picks the experts and their victim slots (the table updates of
// off_plan: a copied expert is a hit for the pass of L + 1) and lists the copies; off_pf_copy performs them.
constexpr int PF_MAX = 16;
struct OffPfList
{
    int count;
    int pad[3];
    unsigned long long src[PF_MAX];
    unsigned long long dst[PF_MAX];
    long long bytes[PF_MAX];
    float logit[256];
};
struct OffPfPlanP
{
    OffLayer L;          // layer L + 1
    const unsigned* recBytes; // [256] the record's own bytes
    const half* gate;    // its router rows [256][2048]
    const half* x;       // the MoE input of layer L [2048]
    OffPfList* list;
    int top;             // experts predicted
    int maxCopies;       // at most this many records copied
    int lfu;
};
// Grid 32, 256 threads: the next layer's router logits of the hidden state, 8 experts per block (one warp each).
KERNEL void __launch_bounds__(256) off_pf_gate(OffPfPlanP p)
{
    PDL_START();
    __shared__ float xs[2048];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < 2048; i += 256)
        xs[i] = __half2float(p.x[i]);
    __syncthreads();
    const int e = blockIdx.x * 8 + warp;
    float acc = 0.0f;
    const uint4* g = reinterpret_cast<const uint4*>(p.gate + (size_t) e * 2048);
    for (int c = lane; c < 256; c += 32)
    {
        const uint4 v = __ldg(g + c);
        const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const float2 f = __half22float2(h[j]);
            acc = fmaf(f.x, xs[c * 8 + 2 * j], acc);
            acc = fmaf(f.y, xs[c * 8 + 2 * j + 1], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0)
        p.list->logit[e] = acc;
}

// One warp: the top p.top logits, then the misses among them (one warp: the tables of a layer are updated by one warp).
KERNEL void __launch_bounds__(32) off_pf_plan(OffPfPlanP p)
{
    PDL_START();
    __shared__ int pred[PF_MAX];
    __shared__ int nPred;
    const OffLayer& L = p.L;
    const int lane = threadIdx.x;
    {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v[j] = __ldcg(&p.list->logit[lane + 32 * j]);
        for (int k = 0; k < p.top && k < PF_MAX; ++k)
        {
            float best = -3.0e38f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (v[j] > best)
                {
                    best = v[j];
                    bi = lane + 32 * j;
                }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                const float ob = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ob > best || (ob == best && oi < bi))
                {
                    best = ob;
                    bi = oi;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (lane + 32 * j == bi)
                    v[j] = -3.4e38f;
            if (lane == 0)
                pred[k] = bi;
        }
        if (lane == 0)
            nPred = p.top < PF_MAX ? p.top : PF_MAX;
    }
    __syncwarp();
    // the misses among them: a victim slot each (not a predicted expert), tables updated, copy listed
    const unsigned clock = __ldcg(L.clock) + 1u;
    int copies = 0;
    for (int k = 0; k < nPred && copies < p.maxCopies; ++k)
    {
        const int e = pred[k];
        const int s0 = L.slot[e];
        const int f = L.cls[e];
        if (s0 >= 0)
        {
            if (lane == 0)
                L.stamp[f][s0] = clock;
            continue;
        }
        if (s0 == -2 || L.host[e] == 0ull)
            continue;
        const int usable = L.active[f];
        if (usable <= 0)
            continue;
        unsigned long long best = ~0ull;
        int victim = -1;
        for (int s = lane; s < usable; s += 32)
        {
            const int owner = L.owner[f][s];
            bool isPred = false;
            for (int i = 0; i < nPred && owner >= 0; ++i)
                isPred |= pred[i] == owner;
            const unsigned age = owner < 0 ? 0u : L.stamp[f][s];
            const unsigned long long key = p.lfu != 0 && owner >= 0 ? ((unsigned long long) __ldcg(&L.freq[owner]) << 32) | age
                                                                      : (unsigned long long) age;
            if (!isPred && key < best)
            {
                best = key;
                victim = s;
            }
        }
        for (int o = 16; o > 0; o >>= 1)
        {
            const unsigned long long ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int ov = __shfl_xor_sync(0xffffffffu, victim, o);
            if (ob < best || (ob == best && ov >= 0 && (victim < 0 || ov < victim)))
            {
                best = ob;
                victim = ov;
            }
        }
        if (victim < 0)
            continue;
        if (lane == 0)
        {
            const unsigned long long d = L.pool[f] + (unsigned long long) victim * (unsigned long long) L.slotBytes[f];
            const int owner = L.owner[f][victim];
            if (owner >= 0)
            {
                L.slot[owner] = -1;
                L.base[owner] = L.host[owner];
            }
            L.owner[f][victim] = e;
            L.stamp[f][victim] = clock;
            L.slot[e] = victim;
            L.base[e] = d;
            p.list->src[copies] = L.host[e];
            p.list->dst[copies] = d;
            p.list->bytes[copies] = min((long long) p.recBytes[e], (long long) L.slotBytes[f]);
        }
        __syncwarp();
        ++copies;
    }
    if (lane == 0)
        p.list->count = copies;
}

// Grid (PF_MAX): block b copies record b of the list (host view -> slot), 256 threads x 16 bytes x 4 in flight.
KERNEL void __launch_bounds__(256) off_pf_copy(OffPfList* list)
{
    PDL_START();
    const int b = blockIdx.x;
    if (b >= list->count)
        return;
    const uint4* src = reinterpret_cast<const uint4*>(list->src[b]);
    uint4* dst = reinterpret_cast<uint4*>(list->dst[b]);
    const long long n = list->bytes[b] / 16;
    for (long long i = threadIdx.x; i < n; i += 4 * 256)
    {
        uint4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j * 256 < n)
                v[j] = src[i + j * 256];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j * 256 < n)
                dst[i + j * 256] = v[j];
    }
}

// ------------------------------------------------------------------------------------------------ deferred n-gram row
// Decode steps: the n-gram embedding of the new token is read and decoded by the host while the GPU already runs the
// embedding and the layers before the first PLE layer. ctl[0] = sequence the host will publish (0: the rows were
// uploaded with the other inputs), ctl[1] = the sequence published once the row is in `src` (host-mapped). The wait is
// bounded: after NG_WAIT_NS (the host thread died or hung) the kernel sets ctl[2] and goes on with the stale row; the
// host reports the failure after the step.
constexpr unsigned long long NG_WAIT_NS = 5000000000ull;
struct NgWaitP
{
    int* ctl;
    const uint4* src;
    uint4* dst;
    int n16; // 16-byte words to copy
};
KERNEL void __launch_bounds__(256) ng_wait(NgWaitP p)
{
    __shared__ int want;
    if (threadIdx.x == 0)
    {
        volatile int* ctl = p.ctl;
        const int w = ctl[0];
        want = w;
        if (w != 0)
        {
            unsigned long long t0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            while (ctl[1] != w)
            {
                unsigned long long t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                if (t - t0 > NG_WAIT_NS)
                {
                    ctl[2] = 1;
                    want = 0;
                    break;
                }
                __nanosleep(200);
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (want == 0)
        return;
    for (int i = threadIdx.x; i < p.n16; i += 256)
        p.dst[i] = __ldcv(p.src + i);
}
