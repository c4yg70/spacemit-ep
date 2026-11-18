// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_pad.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpinePadSingleAxisZeroImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t fast_outer{ 0 };
    int64_t fast_pad_before_bytes{ 0 };
    int64_t fast_input_stride_bytes{ 0 };
    int64_t fast_pad_after_bytes{ 0 };
    int64_t fast_output_stride_bytes{ 0 };

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
