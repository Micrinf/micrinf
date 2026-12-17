// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// Paged KV pool (src/context/pages.rs): page copies (copy-on-write, prefix copies, compaction) and the logical gather of
// the pooled group keys for the prefill's indexer GEMM. Addressing helpers kv_row / kv_grp in common.cuh.

// Copies physical page pairs[i].x to pairs[i].y in region blockIdx.y of the pool. A region is one buffer of `heads`
// blocks of `hstride` bytes, `pbytes` bytes per page in each block (rows of one page are adjacent). grid (pairs,
// regions, heads), 256 threads; pbytes a multiple of 16.
struct KvRegion
{
    unsigned long long base;
    unsigned long long hstride;
    int heads;
    int pbytes;
    unsigned long long pad;
};
struct KvPageCopyP
{
    const KvRegion* regs;
    const int2* pairs;
};
KERNEL void __launch_bounds__(256) kv_page_copy(KvPageCopyP p)
{
    PDL_START();
    const KvRegion rg = p.regs[blockIdx.y];
    if ((int)blockIdx.z >= rg.heads)
        return;
    const int2 pr = p.pairs[blockIdx.x];
    const size_t pb = (size_t)rg.pbytes;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(rg.base) + blockIdx.z * rg.hstride + (size_t)pr.x * pb;
    uint8_t* dst = reinterpret_cast<uint8_t*>(rg.base) + blockIdx.z * rg.hstride + (size_t)pr.y * pb;
    for (size_t o = threadIdx.x * 16; o < pb; o += 256 * 16)
        *reinterpret_cast<uint4*>(dst + o) = *reinterpret_cast<const uint4*>(src + o);
}

// The first ng pooled group keys of a sequence in logical order: out[g] = kg[kv_grp(pt, g)] (128 fp16 each).
// grid (ceil(ng 16 / 256)), 256 threads (one uint4 each).
struct KgGatherP
{
    const uint4* kg;
    const int* pt;
    uint4* out;
    int ng;
};
KERNEL void __launch_bounds__(256) kg_gather(KgGatherP p)
{
    PDL_START();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= p.ng * 16)
        return;
    const int g = i >> 4, c = i & 15;
    p.out[(size_t)g * 16 + c] = p.kg[kv_grp(p.pt, g) * 16 + c];
}
