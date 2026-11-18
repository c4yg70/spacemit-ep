// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_compute_pool_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

using reduce_pool_nc_function_def = mlir::speir::spekernel::spe_reduce_avg_nc_function_def;

struct SpineReducePoolDispatch : SpineCommonPoolDispatch {
    using SpineCommonPoolDispatch::SpineCommonPoolDispatch;

    reduce_pool_nc_function_def kernel_function;

    SpineDims fake_input_shape_;
    SpineDims fake_output_shape_;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
