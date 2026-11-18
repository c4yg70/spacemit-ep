// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_rotary_embedding.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

struct SpineRotaryEmbeddingImpl final : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    mlir::speir::spekernel::spe_binary_function_def     mul_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def     add_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_binary_function_def     sub_vv_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_permute_3d_function_def permute_3d_function{ nullptr };

    using PackFn   = void (*)(SpineRotaryEmbeddingImpl &,
                            SpineComputeContext *,
                            const uint8_t *,
                            uint8_t *,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t);
    using UnpackFn = void (*)(SpineRotaryEmbeddingImpl &,
                              SpineComputeContext *,
                              const uint8_t *,
                              uint8_t *,
                              int64_t,
                              int64_t,
                              int64_t,
                              int64_t);

    PackFn   pack_tile_function{ nullptr };
    UnpackFn unpack_tile_function{ nullptr };

    SpineRotaryEmbeddingRuntimeParams runtime_params_{};
    // Resolved by the operator from input dtypes; the graph registers
    // RotaryEmbedding under two domains whose input order differs, so every
    // tensor lookup goes through this instead of a fixed index.
    SpineRotaryEmbeddingInputBinding  input_binding_{};
    SpineDType                        input_type_{ SpineDType::kUndefined };
    int64_t                           element_byte_size_{ 0 };
    int64_t                           max_sequence_chunk_length_{ 0 };
    int64_t                           sequence_chunk_length_{ 0 };
    int64_t                           sequence_chunk_count_{ 0 };
    int64_t                           scratch_stride_bytes_{ 0 };
    int64_t                           scratch_total_bytes_{ 0 };
    // Highest cache row any position_id selects; resolved in ReDispatch when the
    // position_ids buffer is constant, -1 when it is not known up front.
    int64_t                           max_position_id_{ -1 };
    // Bound in ReDispatch; null when the node carries no position_ids input.
    const void *                      position_ids_data_{ nullptr };

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;
};

}  // namespace spacemit::operators
