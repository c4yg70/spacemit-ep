// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineResizeImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    struct ResizeWindowIndex {};

    int64_t input_output_byte_size{ 0 };

    mlir::speir::spekernel::spe_resize_nearest_nc_function_def kernel_function;

    int64_t                image_rank{ 1 };
    std::array<int64_t, 3> input_image_shape;
    std::array<int64_t, 3> output_image_shape;
    std::array<float, 3>   scale_image;

    ResizeWindowIndex * window_index;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;
};

}  // namespace spacemit::operators
