// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpinePermuteImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    mlir::speir::spekernel::spe_permute_function_def  kernel_function;
    mlir::speir::spekernel::spe_memcpy2d_function_def memcpy2d_function;

    int64_t                             input_output_byte_size{ 0 };
    std::vector<std::array<int64_t, 2>> from_to_pairs;
    std::vector<std::vector<int64_t>>   permutations;

    int64_t permute_block_size{ 0 };
    bool    support_permute_block_tile{ false };

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

struct SpinePermuteExpandImpl : SpinePermuteImpl {
    using SpinePermuteImpl::SpinePermuteImpl;

    std::vector<int64_t> pads;
    int64_t              pad_value{ 0 };

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
};

}  // namespace spacemit::operators
