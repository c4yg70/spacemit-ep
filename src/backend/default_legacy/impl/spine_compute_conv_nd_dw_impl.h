// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once
#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineConvNDDispatchDWConv : SpineConvNDDispatchBase {
    using SpineConvNDDispatchBase::SpineConvNDDispatchBase;

    using dwconv_schedule_function_def = std::function<void(SpineComputeContext *,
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

    mlir::speir::spekernel::spe_dwconv_nc_function_def dwconv_kernel_function;
    dwconv_schedule_function_def                       dwconv_schedule_function;

    void InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                           SpineOperator *                   operator_impl,
                           int64_t                           group) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
