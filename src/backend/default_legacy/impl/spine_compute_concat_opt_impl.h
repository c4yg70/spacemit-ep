// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_compute_concat_impl.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <QuantMode quant_mode_v> struct SpineConcatOptImpl : SpineConcatImpl<quant_mode_v> {
    using SpineConcatImpl<quant_mode_v>::SpineConcatImpl;

    using Base = SpineConcatImpl<quant_mode_v>;

    mlir::speir::spekernel::spe_concat_function_def          concat_function_;
    mlir::speir::spekernel::spe_concat_quantize_function_def concat_quantize_function_;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;
};

}  // namespace spacemit::operators
