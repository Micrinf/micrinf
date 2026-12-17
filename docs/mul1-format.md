# mul1-C store format (CUDA editions 2.5 / 3.8 / 5.2-bit)

The mul1-C editions use the bit structure of the Mac "C" editions (fmt2: tail-biting trellis segments of 128 weights,
row scales, input signs, Walsh-Hadamard rotation) with **one codebook, mul1**, for every trellis-coded part. Only the
codebook differs from the Mac files; layouts, word order, scale definition and hashes are the same.

## Codebook

`mul1(s) = fp16(1024 + bytesum(s * 0x83DCD12D mod 2^32)) * fp16(0x1EEE) + fp16(0xC931)` for a 16-bit state `s`
(`bytesum`: sum of the four bytes of the product). Both GPU kernels (`trellis.cuh`, `experts_prefill.cuh`, `dense_tr.cuh`) and the
AVX2 CPU experts (`trellis_cpu.cpp`) compute it bit-exactly. A row's scale is `LS / (RMS(CB) * sqrt(cols))` with
RMS(mul1) = 1.000312; the decoder only uses the stored scale.

## Expert stores (`d4p-rows4/store.json`)

| key | value |
|---|---|
| `inst3.max_rate_code` | `-1`: every part is mul1 (0..9: parts with code <= it use 3INST, the Mac layout) |
| `inst3.consts` | absent when `max_rate_code` is -1; else the per-code constants (MULT, ADD, MASK, XOR) |
| `trellis.fmt2.rate_bits` | `[192, 256, 320, 384, 448, 512, 640, 768, 896, 1024]` |

Records 64..127 (`64 + 8 c_gu + c_dn`) are always mul1. Extended record ids `256 + 16 c_gu + c_dn` (rate codes 0..9;
codes 8 / 9 are 7 / 8-bit segments) are read with the rule above. The MTP store has its own `store.json`; the two tables are merged (`store::merge_inst3`), and
both being -1 is allowed.

## Dense tensors (`dense-remote.safetensors`, `fmt2_c8` header)

`"version"` 2..4 are accepted; version 4 adds `"codebook": "mul1"` (default; per entry `"mul1"` or `"3inst"`). A mul1
entry has no `consts`. Keys `<base>.<tag>_{words,scales,signs}`, layouts rows4 / rows1 and the shared-sign groups
(qkv + z, shared gate + up, MTP q/k/v, MTP gate/up) are as in the Mac editions. Allowed (tag, bits): `c8` 1024 / 896,
`c5` 768 / 640 / 512, `s1` 512. Tensors: projections, hyper-connection projections, embedding (rows1, optionally on the
SSD: `"storage": "ssd"`), `lm_head` stage 1 (`s1`, rows4) and stage 2 (rescoring rows), `lm_head_full` (both heads, the
engine loads one), MTP dense.

## n-gram and embedding files

`ngram-c8b/` (132-byte records, 4096-byte blocks of 31 records, `format.json` with `"codebook": "mul1"`) and
`ngram-c8b-tiers/` (resident rows); `embed-c8b/` (2.5-bit: the embedding rows on the SSD, 2048-byte rows after a 4096-byte
header, `"codebook": "mul1"`). A model folder without `ngram-c8b/format.json` is refused.

## Known cost

mul1 is less accurate than 3INST above 5 bits (RMS error +17 % at 6 bits, +57 % at 7, +143 % at 8): the 7 / 8-bit
segments are a consequence of the codebook choice, not of the layout.
