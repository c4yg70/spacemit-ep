// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI
#pragma once

#include "backend/default_legacy/impl/spine_compute_conv_nd_dw_impl.h"
#include "backend/default_legacy/impl/spine_compute_direct_depthwise_kernel.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineConvNDDispatchDWDirectS8F32 : SpineConvNDDispatchDWConv {
    using SpineConvNDDispatchDWConv::SpineConvNDDispatchDWConv;

    mlir::speir::spekernel::spe_direct_depthwise_conv2d_dyn_s8f32_function_def direct_dwconv_kernel_function{ nullptr };

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
