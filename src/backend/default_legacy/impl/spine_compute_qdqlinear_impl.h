// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

#define SpineQDQLinearImplQ        0
#define SpineQDQLinearImplDQ       1
#define SpineQDQLinearImplDynamicQ 2

using quantize_dequantize_function_def = mlir::speir::spekernel::spe_quantize_function_def;

template <size_t qdq_type> struct SpineQDQLinearImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t input_byte_size{ 0 };
    int64_t scale_byte_size{ 0 };
    int64_t zp_byte_size{ 0 };

    int64_t                output_byte_size{ 0 };
    std::array<int64_t, 3> output_dims_range;

    quantize_dequantize_function_def                kernel_function;
    mlir::speir::spekernel::spe_reduce_function_def reduce_minmax_function;
    SpineDType                                      input_data_type{ SpineDType::kUndefined };
    SpineDType                                      output_data_type{ SpineDType::kUndefined };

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
