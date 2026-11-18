// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default_legacy/impl/spine_compute_dense_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineConvNDDispatchBase : SpineGemmDispatchMMT4D {
    using SpineGemmDispatchMMT4D::SpineGemmDispatchMMT4D;

    bool with_im2col{ false };

    int64_t in_channels{ 1 };
    int64_t out_channels{ 1 };
    int64_t group_in_channels{ 1 };
    int64_t group_out_channels{ 1 };
    int64_t kernel_element_size{ 1 };

    int64_t                kernel_rank{ 1 };
    int64_t                group{ 1 };
    std::array<int64_t, 3> format_kernel_shape;
    std::array<int64_t, 3> format_strides;
    std::array<int64_t, 3> format_dilations;
    std::array<int64_t, 6> format_pads;

    std::array<int64_t, 3> input_image_shape;
    std::array<int64_t, 3> output_image_shape;

    int64_t convnd_group_thread{ 1 };

    void SetConvNDParams(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl);
};

struct SpineConvNDDispatchMMT4D : SpineConvNDDispatchBase {
    using SpineConvNDDispatchBase::SpineConvNDDispatchBase;

    mlir::speir::spekernel::spe_im2col_function_def im2col_function;

    bool with_im2col_in_kernel{ false };

    bool SpecialLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayout(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor &, SpineOperator *) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};
}  // namespace spacemit::operators
