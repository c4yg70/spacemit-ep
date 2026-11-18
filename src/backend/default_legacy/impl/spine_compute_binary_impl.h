// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

template <bool is_static_quantized> struct SpineBinaryImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t input_byte_size{ 0 };
    int64_t output_byte_size{ 0 };

    SpineDims lhs_dims;
    SpineDims rhs_dims;
    SpineDims out_dims;

    SpineDims lhs_strides;
    SpineDims rhs_strides;

    SpineDims lhs_shape_strides;
    SpineDims rhs_shape_strides;

    int64_t lhs_outer_shape_size{ 0 };
    int64_t rhs_outer_shape_size{ 0 };
    int64_t outer_shape_size{ 0 };

    int64_t lhs_inner_shape_size{ 0 };
    int64_t rhs_inner_shape_size{ 0 };
    int64_t inner_shape_size{ 0 };

    int64_t kernel_function_index{ 0 };

    bool lhs_use_packed_constant{ false };
    bool rhs_use_packed_constant{ false };

    void * packed_constant_buffer{ nullptr };

    std::array<mlir::speir::spekernel::spe_binary_function_def, 2>          kernel_function;
    std::array<mlir::speir::spekernel::spe_binary_quantize_function_def, 2> quantized_kernel_function;

    bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;
};

}  // namespace spacemit::operators
