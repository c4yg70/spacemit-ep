// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

// Special fast path for Conv1x1 that is equivalent to weighted reduce-add on channel axis.
// NHWC semantics:
//   input : [N, H, W, C]
//   weight: [1, C, 1, 1]
//   output: [N, H, W, 1]
struct SpineConvNDReduceOptDispatch : SpineComputeDispatch {
    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

  private:
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t input_channels_{ 0 };
    int64_t output_channels_{ 0 };
    int64_t input_output_byte_size{ 0 };

    mlir::speir::spekernel::spe_permute_function_def permute_function;
    mlir::speir::spekernel::spe_binary_function_def  vfmacc_function;
};

}  // namespace spacemit::operators
