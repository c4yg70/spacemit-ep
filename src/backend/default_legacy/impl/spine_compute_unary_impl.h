// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <bool is_quantized> struct SpineUnaryImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override { return true; };

    void ReCompileLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    int64_t input_output_byte_size{ 0 };

    float   input_scale;
    float   output_scale;
    int32_t input_zero_point;
    int32_t output_zero_point;

    mlir::speir::spekernel::spe_unary_config                unary_config;
    mlir::speir::spekernel::spe_unary_quantize_function_def quantize_kernel_function;
    mlir::speir::spekernel::spe_unary_function_def          kernel_function;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override {
        return true;
    };
};

}  // namespace spacemit::operators
