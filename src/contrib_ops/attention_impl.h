// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "attention.h"
#include "spe_kernel_func_types.h"
#include "spert.hpp"

namespace mlir::speir::speoperator::detail {
// Private metadata and exact scratch contract shared by Default and contrib.
struct AttentionAttributes {
    int64_t heads{};
    float   q_scale{ 1 }, k_scale{ 1 }, v_scale{ 1 }, qk_scale{ 1 };
};

struct AttentionKernels {
    int64_t                              mb{}, nb{}, kb{};
    spekernel::spe_pack_function_def     pack_a, pack_k, pack_v;
    spekernel::spe_mmt4d_function_def    gemm;
    spekernel::spe_softmax_function_def  softmax;
    spekernel::spe_binary_function_def   scale;
    spekernel::spe_memcpy2d_function_def copy;
    bool                                 value_nk_view{};
};

struct AttentionContext {
    uint64_t                   version;
    AttentionAttributes        attributes;
    int64_t                    rank, batch, sequence, qk_dimension, value_dimension;
    spacemit::core::SpineDType dtype;
    int64_t                    shapes[4][4];
    int64_t                  mask_count, mask_ranks[2], mask_shapes[2][4], mask_strides[2][4], broadcast_strides[2][4];
    int64_t                  strides[4][4];
    const AttentionKernels * kernels;
};

struct AttentionWorkspace {
    size_t  k{}, v{}, kv{}, q{}, a{}, scores{}, p{}, softmax{}, pad{}, bytes{};
    int64_t rows{};
    bool    overflow{};
};

const char *       ConfigureAttention(const spacemit::core::SpineMemref *,
                                      int64_t,
                                      const spacemit::core::SpineMemref *,
                                      int64_t,
                                      const char *,
                                      bool,
                                      uint64_t arch,
                                      int64_t  vector_bits,
                                      AttentionContext *);
// row_limit is explicit; zero budget means no additional byte cap. External
// callers use at most kernels->mb rows, never an entire score matrix.
AttentionWorkspace PlanAttention(const AttentionContext &, int64_t row_limit, size_t budget = 0);
size_t             AttentionWorkspaceBytes(const AttentionContext &);
void               ExecuteAttention(const AttentionContext &,
                                    spacemit::core::SpineMemref *,
                                    int64_t,
                                    spacemit::core::SpineMemref *,
                                    int64_t,
                                    int64_t                 worker,
                                    int64_t                 workers,
                                    spert::SharedBufferView shared,
                                    spert::SharedBufferView external,
                                    bool                    swin);
int32_t            PrepareAttention(SpineCompilerRuntimeContext *,
                                    int64_t,
                                    const spacemit::core::SpineMemref *,
                                    int64_t,
                                    const spacemit::core::SpineMemref *,
                                    int64_t,
                                    const char *,
                                    bool swin);
void               ForwardAttention(spert::Context *,
                                    void *,
                                    spacemit::core::SpineMemref *,
                                    int64_t,
                                    spacemit::core::SpineMemref *,
                                    int64_t,
                                    bool swin);
}  // namespace mlir::speir::speoperator::detail
