// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineScatterNDImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t   data_elem_size{ 0 };
    int64_t   data_type_size{ 0 };
    SpineDims data_shape;
    SpineDims data_strides;

    int64_t slice_size{ 0 };
    int64_t index_depth{ 0 };
    int64_t num_updates{ 0 };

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
