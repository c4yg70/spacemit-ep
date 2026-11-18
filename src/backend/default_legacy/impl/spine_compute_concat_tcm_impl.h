// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_compute_concat_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <QuantMode quant_mode_v> struct SpineConcatTCMImpl : SpineConcatImpl<quant_mode_v> {
    using SpineConcatImpl<quant_mode_v>::SpineConcatImpl;

    using Base = SpineConcatImpl<quant_mode_v>;

    mlir::speir::spekernel::spe_concat_function_def          tcm_concat_function_;
    mlir::speir::spekernel::spe_memcpy_quantize_function_def memcpy_quantize_kernel_function;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
