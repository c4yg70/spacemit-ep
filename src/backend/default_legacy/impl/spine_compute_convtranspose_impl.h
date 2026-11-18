// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_compute_conv_nd_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

struct SpineConvTransposeNDDispatchMMT4D : SpineConvNDDispatchBase {
    using SpineConvNDDispatchBase::SpineConvNDDispatchBase;

    std::array<int64_t, 3> format_output_pads;

    mlir::speir::spekernel::spe_col2im_nwc_function_def col2im_nwc_function;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void InitDenseEpilogue(SpineDefaultLegacyGraphExecutor &, SpineOperator *, int64_t) final;

    void SetDenseEpilogue(SpineComputeContext *,
                          SpineOperatorPackedTensor &,
                          SpineOperatorPackedTensor &,
                          SpineOperatorPackedTensor &,
                          SpineOperatorPackedTensor *,
                          SpineOperatorPackedTensor *,
                          void *,
                          int64_t,
                          void *) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    SpineDType col2im_type;
    int64_t    col2im_byte_size;
};

}  // namespace spacemit::operators
