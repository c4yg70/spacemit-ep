// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <bool is_quantized> struct SpineSoftmaxDispatch : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t precision_mode_{ 1 };
    bool    use_fused_quantized_kernel_{ false };
    bool    rowwise_{ false };
    int64_t input_byte_size{ 0 };
    int64_t output_byte_size{ 0 };
    int64_t temp_byte_size{ 0 };
    int64_t cache_buffer_size{ 0 };
    int64_t temp_buffer_size{ 0 };

    int64_t input_scale_byte_size{ 0 };
    int64_t input_zp_byte_size{ 0 };
    int64_t output_scale_byte_size{ 0 };
    int64_t output_zp_byte_size{ 0 };

    float input_scale_fp32{ 1.0f };
    float output_scale_fp32{ 1.0f };

    std::array<int64_t, 3> format_output_dims;

    mlir::speir::spekernel::spe_softmax_function_def                 kernel_function{ nullptr };
    mlir::speir::spekernel::spe_softmax_quantize_single_function_def quantized_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_quantize_function_def                dq_kernel_function{ nullptr };
    mlir::speir::spekernel::spe_quantize_function_def                q_kernel_function{ nullptr };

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
