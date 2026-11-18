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
using ::spacemit::core::SpineDType;

struct SpineCompareImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    enum class Kind { EQ, GT, GE, LT, LE };

    using schedule_function_def =
        std::function<void(SpineComputeContext *, SpineComputeDispatch *, void *, void *, void *)>;

    using kernel_function_def = std::function<void(void *, size_t, void *, size_t, void *, size_t, int64_t)>;

    schedule_function_def schedule_function;
    kernel_function_def   kernel_function;

    int64_t type_size{ 0 };

    SpineDType input_data_type{};

    std::vector<SpineDims> input_dims;
    std::vector<SpineDims> output_dims;
    std::vector<SpineDims> input_strides;
    std::vector<SpineDims> output_strides;
    Kind                   kind{ Kind::EQ };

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
