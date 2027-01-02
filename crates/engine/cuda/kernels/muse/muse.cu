// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//
// CUDA kernels of Muse Glimmer 1.5 30B: the second translation unit of the engine (build.rs compiles it into its own
// fatbin, loaded only for this model). The computations port the Metal engine's Muse kernels (kernels/muse_*.metal) and
// were validated on an RTX 3080 with the experimental runner of the muse-cuda-3080 branch (decode parity of every code,
// KLD against the BF16 reference, speculative output equal to plain greedy output).
//
// Entry points: `muse_<operation>_<what>[_<step>]`; the products carry their format (codes.cuh):
//   staged: x1w9 x1w11 x1w14 (BCQ *x1), tr192 .. tr640 (3INST C5), c8 (3INST C8)
//   fragment-major: fm7 .. fm11 (T4-L18, 7..11 words per segment), fmn3f (N3F 3.0), fmn3f2_35 (N3F2 3.5), fmn3f2 (N3F2 4.0)
// crates/engine/cuda/src/muse/linear.rs picks them by the same names; a test checks that every name it can pick is here.
#include "common.cuh"
#include "codes.cuh"
#include "dense.cuh"
#include "fm.cuh"
#include "dense_prefill.cuh"
#include "norms.cuh"
#include "attention.cuh"
#include "draft.cuh"

// ------------------------------------------------------------------------------------------------ element-wise steps
KERNEL void __launch_bounds__(256) muse_embed_rows(MuseEmbedP p) { embed_rows(p); }
KERNEL void __launch_bounds__(256) muse_norm_rows(MuseNormP p) { norm_rows(p); }
KERNEL void __launch_bounds__(256) muse_norm_add(MuseNormP p) { norm_add(p); }
KERNEL void __launch_bounds__(256) muse_rotate_norm_split(MuseRotP p) { rotate_norm_split(p); }
KERNEL void __launch_bounds__(256) muse_rotate_split(MuseRotP p) { rotate_split(p); }
KERNEL void __launch_bounds__(13 * 32) muse_rotate_warps(MuseRotP p) { rotate_warps(p); }
KERNEL void __launch_bounds__(256) muse_head_softcap(MuseHeadP p) { head_softcap(p); }
KERNEL void __launch_bounds__(256) muse_head_ban(MuseHeadP p) { head_ban(p); }
KERNEL void __launch_bounds__(1024) muse_head_argmax(MuseHeadP p) { head_argmax(p); }
KERNEL void __launch_bounds__(32) muse_count_set(MuseCountP p) { if (threadIdx.x == 0) *p.p = p.v; }
KERNEL void __launch_bounds__(32) muse_count_add(MuseCountP p) { if (threadIdx.x == 0) *p.p += p.v; }

// ------------------------------------------------------------------------------------------------ attention
KERNEL void __launch_bounds__(128) muse_attention_prepare(MuseAttnP p) { attention_prepare(p); }
KERNEL void __launch_bounds__(128) muse_attention_tensor(MuseAttnP p) { attention_tensor<16>(p); }
KERNEL void __launch_bounds__(128) muse_attention_tensor_draft(MuseAttnP p) { attention_tensor<4>(p); }
KERNEL void __launch_bounds__(128) muse_attention_prefill(MuseAttnP p) { attention_prefill(p); }
KERNEL void __launch_bounds__(128) muse_attention_merge(MuseAttnP p) { attention_merge(p); }
KERNEL void __launch_bounds__(128) muse_tree_commit(MuseRowsP p) { tree_commit(p); }
KERNEL void __launch_bounds__(256) muse_tree_rows_keep(MuseRowsP p) { rows_keep(p); }

// ------------------------------------------------------------------------------------------------ the draft
KERNEL void __launch_bounds__(256) muse_draft_copy_cols(MuseRowsP p) { draft_copy_cols(p); }
KERNEL void __launch_bounds__(256) muse_draft_conv(MuseConvP p) { draft_conv(p); }
KERNEL void __launch_bounds__(128) muse_draft_prepare(MuseDraftQkP p) { draft_prepare(p); }
KERNEL void __launch_bounds__(256) muse_draft_projection(MuseTopP p) { draft_projection(p); }
KERNEL void __launch_bounds__(1024) muse_draft_top_local(MuseTopP p) { draft_top_local(p); }
KERNEL void __launch_bounds__(1024) muse_draft_top_merge(MuseTopP p) { draft_top_merge(p); }

// ------------------------------------------------------------------------------------------------ staged products
// (bf16 outputs; the head's format also has the f32 kernels it runs: 1..4 rows on 4 warps, 5..16 rows on 1 or 2 tiles)
#define MUSE_STAGED(X) X(x1w9, 9) X(x1w11, 11) X(x1w14, 14) X(tr192, 192) X(tr256, 256) X(tr320, 320) X(tr384, 384) \
    X(tr448, 448) X(tr512, 512) X(tr640, 640) X(c8, 1024)

#define MUSE_DENSE_ROWS(F, NB, M, W) \
    KERNEL void __launch_bounds__(W * 32) muse_dense_rows##M##_warps##W##_##F(MuseDenseP p) { dense_rows<NB, M, W, bf16>(p); }
#define MUSE_DENSE_ROWS_ALL(F, NB)                                                                                     \
    MUSE_DENSE_ROWS(F, NB, 1, 4) MUSE_DENSE_ROWS(F, NB, 2, 4) MUSE_DENSE_ROWS(F, NB, 3, 4) MUSE_DENSE_ROWS(F, NB, 4, 4)     \
    MUSE_DENSE_ROWS(F, NB, 1, 8) MUSE_DENSE_ROWS(F, NB, 2, 8) MUSE_DENSE_ROWS(F, NB, 3, 8) MUSE_DENSE_ROWS(F, NB, 4, 8)     \
    MUSE_DENSE_ROWS(F, NB, 1, 16) MUSE_DENSE_ROWS(F, NB, 2, 16) MUSE_DENSE_ROWS(F, NB, 3, 16) MUSE_DENSE_ROWS(F, NB, 4, 16)
#define MUSE_DENSE_TILES(F, NB, NT) \
    KERNEL void __launch_bounds__(128) muse_dense_tiles##NT##_##F(MuseDenseP p) { dense_mma<NB, NT, bf16>(p); }
#define MUSE_DENSE_SPLIT(F, NB, NT, SW) \
    KERNEL void __launch_bounds__(SW * 32) muse_dense_split_tiles##NT##_warps##SW##_##F(MuseDenseP p) { dense_split<NB, NT, bf16, SW>(p); }
#define MUSE_DENSE_SPLIT64(F, NB, NT) \
    KERNEL void __launch_bounds__(256) muse_dense_split_tiles##NT##_##F(MuseDenseP p) { dense_split64<NB, NT, bf16>(p); }
#define MUSE_DENSE_STAGED(F, NB)                                                                                       \
    MUSE_DENSE_ROWS_ALL(F, NB)                                                                                         \
    MUSE_DENSE_TILES(F, NB, 1) MUSE_DENSE_TILES(F, NB, 2) MUSE_DENSE_TILES(F, NB, 4) MUSE_DENSE_TILES(F, NB, 8)         \
    MUSE_DENSE_SPLIT(F, NB, 1, 4) MUSE_DENSE_SPLIT(F, NB, 2, 4) MUSE_DENSE_SPLIT(F, NB, 1, 8) MUSE_DENSE_SPLIT(F, NB, 2, 8) \
    MUSE_DENSE_SPLIT64(F, NB, 4) MUSE_DENSE_SPLIT64(F, NB, 8)                                                          \
    KERNEL void __launch_bounds__(256) muse_dense_blocks_prefill_##F(MuseDenseP p) { dense_tile<NB, bf16>(p); }        \
    KERNEL void __launch_bounds__(256, 3) muse_dense_blocks3_prefill_##F(MuseDenseP p) { dense_tile3<NB, bf16>(p); }   \
    KERNEL void __launch_bounds__(32) muse_codes_decode_##F(MuseDenseP p) { codes_decode<NB>(p); }
MUSE_STAGED(MUSE_DENSE_STAGED)

KERNEL void __launch_bounds__(128) muse_dense_rows1_warps4_tr640_f32(MuseDenseP p) { dense_rows<640, 1, 4, float>(p); }
KERNEL void __launch_bounds__(128) muse_dense_rows2_warps4_tr640_f32(MuseDenseP p) { dense_rows<640, 2, 4, float>(p); }
KERNEL void __launch_bounds__(128) muse_dense_rows3_warps4_tr640_f32(MuseDenseP p) { dense_rows<640, 3, 4, float>(p); }
KERNEL void __launch_bounds__(128) muse_dense_rows4_warps4_tr640_f32(MuseDenseP p) { dense_rows<640, 4, 4, float>(p); }
KERNEL void __launch_bounds__(128) muse_dense_tiles1_tr640_f32(MuseDenseP p) { dense_mma<640, 1, float>(p); }
KERNEL void __launch_bounds__(128) muse_dense_tiles2_tr640_f32(MuseDenseP p) { dense_mma<640, 2, float>(p); }

// ------------------------------------------------------------------------------------------------ fragment-major products
// The measured policy of the RTX 3080 (crates/engine/cuda/src/muse/linear.rs): the 1..4-row kernels by shape ("ahead":
// the next segment's words are loaded before this one is decoded), the direct-window decode ("direct") for T4 except at
// 2..4 rows and in the 5..64-row kernel at 10 words, row-set loads in the one-piece prefill kernel for T4 of <= 10 words,
// and 2 blocks per SM in the prefill kernel for 16 words (fmn3f2).
#define MUSE_FM_ROWS(F, NB, M, W, PF, DIR, SUF) \
    KERNEL void __launch_bounds__(W * 32) muse_dense_fm_rows##M##_warps##W##SUF##_##F(MuseDenseP p) { fm_rows<NB, M, W, PF, bf16, DIR>(p); }
#define MUSE_FM_TILES(F, NB, NT, DIR, SUF) \
    KERNEL void __launch_bounds__(128) muse_dense_fm_tiles##NT##SUF##_##F(MuseDenseP p) { fm_mma_rows<NB, NT, true, bf16, DIR>(p); }
#define MUSE_FM_SPLIT(F, NB, NT, SW, DIR) \
    KERNEL void __launch_bounds__(SW * 32) muse_dense_fm_split_tiles##NT##_warps##SW##_##F(MuseDenseP p) { fm_split<NB, NT, SW, (NT >= 2), bf16, DIR>(p); }
#define MUSE_FM_COMMON(F, NB, DIR)                                                                                     \
    MUSE_FM_SPLIT(F, NB, 1, 4, DIR) MUSE_FM_SPLIT(F, NB, 2, 4, DIR) MUSE_FM_SPLIT(F, NB, 4, 4, DIR) MUSE_FM_SPLIT(F, NB, 8, 4, DIR) \
    MUSE_FM_SPLIT(F, NB, 1, 8, DIR) MUSE_FM_SPLIT(F, NB, 2, 8, DIR) MUSE_FM_SPLIT(F, NB, 4, 8, DIR) MUSE_FM_SPLIT(F, NB, 8, 8, DIR) \
    KERNEL void __launch_bounds__(32) muse_codes_decode_##F(MuseDenseP p) { fm_codes_decode<NB>(p); }

// T4: 1 row: 4 or 8 warps (direct); 2 rows: 8 ahead, 8, 4 ahead; 3..4 rows: 8, 4, 4 ahead
#define MUSE_FM_T4(F, NB, MMA_DIR, ROWSET)                                                                            \
    MUSE_FM_ROWS(F, NB, 1, 4, false, true, _direct) MUSE_FM_ROWS(F, NB, 1, 8, false, true, _direct)                  \
    MUSE_FM_ROWS(F, NB, 2, 8, true, false, _ahead) MUSE_FM_ROWS(F, NB, 2, 8, false, false, )                         \
    MUSE_FM_ROWS(F, NB, 2, 4, true, false, _ahead)                                                                    \
    MUSE_FM_ROWS(F, NB, 3, 8, false, false, ) MUSE_FM_ROWS(F, NB, 3, 4, false, false, ) MUSE_FM_ROWS(F, NB, 3, 4, true, false, _ahead) \
    MUSE_FM_ROWS(F, NB, 4, 8, false, false, ) MUSE_FM_ROWS(F, NB, 4, 4, false, false, ) MUSE_FM_ROWS(F, NB, 4, 4, true, false, _ahead) \
    MUSE_FM_TILES(F, NB, 1, MMA_DIR, ) MUSE_FM_TILES(F, NB, 2, MMA_DIR, ) MUSE_FM_TILES(F, NB, 4, MMA_DIR, )          \
    MUSE_FM_TILES(F, NB, 8, MMA_DIR, )                                                                               \
    MUSE_FM_COMMON(F, NB, true)                                                                                       \
    KERNEL void __launch_bounds__(256) muse_dense_fm_blocks_prefill_##F(MuseDenseP p) { dense_tile<NB, bf16, true>(p); } \
    KERNEL void __launch_bounds__(256, 3) muse_dense_fm_blocks3_prefill_##F(MuseDenseP p) { dense_tile3<NB, bf16, ROWSET, true>(p); }
MUSE_FM_T4(fm7, 1107, true, true)
MUSE_FM_T4(fm8, 1108, true, true)
MUSE_FM_T4(fm9, 1109, true, true)
MUSE_FM_T4(fm10, 1110, false, true)
MUSE_FM_T4(fm11, 1111, true, false)

// TF (N3F 3.0, N3F2 3.5, N3F2 4.0): 1 row: 16, 4 ahead; 2 rows: 16 ahead, 4 ahead; 3..4 rows: 8 ahead, 4 ahead (N3F2 3.5
// takes the TF tables and N3F's prefill bound: not measured on its own)
#define MUSE_FM_TF(F, NB, MINB)                                                                                       \
    MUSE_FM_ROWS(F, NB, 1, 16, false, false, ) MUSE_FM_ROWS(F, NB, 1, 4, true, false, _ahead)                        \
    MUSE_FM_ROWS(F, NB, 2, 16, true, false, _ahead) MUSE_FM_ROWS(F, NB, 2, 4, true, false, _ahead)                   \
    MUSE_FM_ROWS(F, NB, 3, 8, true, false, _ahead) MUSE_FM_ROWS(F, NB, 3, 4, true, false, _ahead)                    \
    MUSE_FM_ROWS(F, NB, 4, 8, true, false, _ahead) MUSE_FM_ROWS(F, NB, 4, 4, true, false, _ahead)                    \
    MUSE_FM_TILES(F, NB, 1, false, ) MUSE_FM_TILES(F, NB, 2, false, ) MUSE_FM_TILES(F, NB, 4, false, )              \
    MUSE_FM_TILES(F, NB, 8, false, )                                                                                 \
    MUSE_FM_COMMON(F, NB, false)                                                                                      \
    KERNEL void __launch_bounds__(256, MINB) muse_dense_fm_blocks_prefill_##F(MuseDenseP p) { dense_tile<NB, bf16, false>(p); } \
    KERNEL void __launch_bounds__(256, 3) muse_dense_fm_blocks3_prefill_##F(MuseDenseP p) { dense_tile3<NB, bf16, false, false>(p); }
MUSE_FM_TF(fmn3f, 7012, 0)
MUSE_FM_TF(fmn3f2_35, 7014, 0)
MUSE_FM_TF(fmn3f2, 7016, 2)
