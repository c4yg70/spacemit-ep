// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_concat.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <QuantMode quant_mode_v> struct SpineConcatImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    static constexpr bool kIsQDQRequant = quant_mode_v == QuantMode::QDQRequant;
    static constexpr bool kIsDQOnly     = quant_mode_v == QuantMode::DQOnly;

    mlir::speir::spekernel::spe_memcpy2d_function_def          kernel_function;
    mlir::speir::spekernel::spe_memcpy2d_quantize_function_def kernel_quantize_function;
    mlir::speir::spekernel::spe_dequantize_function_def        kernel_dequantize_function;

    int64_t                             axis{ -1 };
    int64_t                             input_output_byte_size{ 0 };
    int64_t                             input_byte_size{ 0 };
    int64_t                             output_byte_size{ 0 };
    std::vector<std::array<int64_t, 3>> input_dims;
    std::vector<std::array<int64_t, 3>> input_strides;
    std::array<int64_t, 3>              output_dims;
    std::array<int64_t, 3>              output_strides;
    std::vector<float>                  input_scales;
    float                               output_scale;
    std::vector<int32_t>                input_zero_points;
    int32_t                             output_zero_point;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
