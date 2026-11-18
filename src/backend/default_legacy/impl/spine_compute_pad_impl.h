// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_pad.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpinePadImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    using kernel_function_def = void (*)(void *,
                                         void *,
                                         const SpineDims &,
                                         const SpineDims &,
                                         const std::vector<int64_t> &,
                                         int64_t,
                                         int64_t,
                                         float,
                                         SpinePadMode);

    std::vector<int64_t> pads;
    float                value{ 0.0f };
    SpinePadMode         mode{ SpinePadMode::Constant };
    int64_t              output_numel{ -1 };
    kernel_function_def  kernel_function{ nullptr };

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;
    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
