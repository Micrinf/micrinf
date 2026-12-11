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
                unsigned best = 0xffffffffu;
                int victim = -1;
                for (int s = lane; s < usable; s += 32)
                {
                    const int owner = L.owner[f][s];
                    bool inPass = false;
                    for (int i = 0; i < distinct && owner >= 0; ++i)
                        inPass |= experts[i] == owner;
                    const unsigned age = owner < 0 ? 0u : L.stamp[f][s];
                    if (!inPass && age < best)
                    {
                        best = age;
                        victim = s;
                    }
                }
                for (int o = 16; o > 0; o >>= 1)
                {
                    const unsigned ob = __shfl_xor_sync(0xffffffffu, best, o);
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
