// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineGatherNDImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t input_output_byte_size{ 0 };
    int64_t batch_dims{ 0 };
    int64_t indices_last_dim{ 0 };
    int64_t slice_size{ 0 };
    int64_t batch_elem_stride{ 0 };
    int64_t output_outer_size{ 0 };
    int64_t batch_count{ 1 };
    int64_t slices_per_batch{ 0 };

    SpineDims            data_shape;
    SpineDims            gather_dims;
    std::vector<int64_t> gather_elem_strides;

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
