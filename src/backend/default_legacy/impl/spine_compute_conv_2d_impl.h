// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineConv2DDispatchDirectConv : SpineConvNDDispatchBase {
    using SpineConvNDDispatchBase::SpineConvNDDispatchBase;

    using direct_conv2d_block_function_call = std::function<void(SpineComputeContext *,
                                                                 SpineConv2DDispatchDirectConv *,
                                                                 BlockPtr<4> &,
                                                                 BlockPtr<2> &,
                                                                 BlockPtr<4> &,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *,
                                                                 void *,
                                                                 void *)>;

    int64_t conv2d_h_tile{ 0 };
    int64_t conv2d_w_tile{ 0 };

    int64_t conv2d_h_thread{ 0 };
    int64_t conv2d_w_thread{ 0 };

    mlir::speir::spekernel::spe_direct_conv2d_function_def                  direct_conv2d_kernel_function;
    mlir::speir::spekernel::spe_direct_conv1d_quantize_channel_function_def direct_conv1d_quantize_channel_function;
    mlir::speir::spekernel::spe_pack_slide_function_def                     pack_slide_function;
    mlir::speir::spekernel::spe_pack_slide_shuffle_function_def             pack_slide_shuffle_function;

    direct_conv2d_block_function_call block_function_call;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                           SpineOperator *                   operator_impl,
                           int64_t                           group) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};
}  // namespace spacemit::operators
