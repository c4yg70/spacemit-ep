// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

using window_pool_schedule_function_def = std::function<void(SpineComputeContext *,
                                                             SpineComputeDispatch *,
                                                             SpineOperatorPackedTensor *,
                                                             SpineOperatorPackedTensor *,
                                                             SpineOperatorPackedTensor *,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             SpineDims &,
                                                             int64_t,
                                                             void *)>;

struct SpineCommonPoolDispatch : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t a_byte_size{ 0 };
    int64_t b_byte_size{ 0 };
    int64_t c_byte_size{ 0 };

    int64_t kernel_element_size{ 0 };
    void *  pad_buffer{ nullptr };

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

using window_pool_nc_function_def = mlir::speir::spekernel::spe_avgpool_nc_function_def;

struct SpineWindowPoolDispatch : SpineCommonPoolDispatch {
    using SpineCommonPoolDispatch::SpineCommonPoolDispatch;

    window_pool_nc_function_def       kernel_function;
    window_pool_schedule_function_def schedule_function;

    int64_t                kernel_rank{ 1 };
    std::array<int64_t, 3> format_kernel_shape;
    std::array<int64_t, 3> format_strides;
    std::array<int64_t, 3> format_dilations;
    std::array<int64_t, 6> format_pads;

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
