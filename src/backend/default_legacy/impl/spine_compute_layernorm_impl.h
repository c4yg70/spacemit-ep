// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <bool with_skip> struct SpineLayerNormImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    float epsilon;

    int64_t                input_byte_size;
    int64_t                output_byte_size;
    int64_t                internal_byte_size;
    std::array<int64_t, 2> output_dims_range;
    std::array<int64_t, 3> format_output_dims{
        { 0, 0, 0 }
    };
    int64_t axis_{ -1 };
    bool    simplified_{ false };
    bool    is_quantized{ false };

    mlir::speir::spekernel::spe_layernorm_function_def      kernel_function{ nullptr };
    mlir::speir::spekernel::spe_layernorm_nc_function_def   nc_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_skip_layernorm_function_def skip_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_quantize_function_def       dq_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_quantize_function_def       q_kernel_function{ nullptr };

    float input_scale{ 1.0f };
    float output_scale{ 1.0f };

    int64_t input_scale_byte_size{ 0 };
    int64_t output_scale_byte_size{ 0 };
    int64_t input_zp_byte_size{ 0 };
    int64_t output_zp_byte_size{ 0 };
    int64_t temp_input_buffer_size{ 0 };
    int64_t temp_output_buffer_size{ 0 };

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
