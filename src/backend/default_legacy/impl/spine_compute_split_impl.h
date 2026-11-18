// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineSplitImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    int64_t                                           input_output_byte_size{ 0 };
    int64_t                                           axis;
    mlir::speir::spekernel::spe_memcpy2d_function_def memcpy2d_function;
    mlir::speir::spekernel::spe_split_function_def    split_func_;

    void operator()(                                     //
        SpineComputeContext *       context,             //
        SpineOperatorPackedTensor * input_tensors,       //
        int64_t                     input_tensor_size,   //
        SpineOperatorPackedTensor * output_tensors,      //
        int64_t                     output_tensor_size,  //
        void *                      prologue_args,       //
        void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;
};

struct SpineSplitOptImpl : SpineSplitImpl {
    using SpineSplitImpl::SpineSplitImpl;

    void operator()(                                     //
        SpineComputeContext *       context,             //
        SpineOperatorPackedTensor * input_tensors,       //
        int64_t                     input_tensor_size,   //
        SpineOperatorPackedTensor * output_tensors,      //
        int64_t                     output_tensor_size,  //
        void *                      prologue_args,       //
        void *                      epilogue_args) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
