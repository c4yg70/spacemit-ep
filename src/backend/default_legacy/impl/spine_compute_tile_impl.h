// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

struct SpineTileImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    struct RepeatSegment {
        int64_t   axis{ 0 };
        int64_t   repeat{ 1 };
        int64_t   outer{ 1 };
        int64_t   dim{ 1 };
        int64_t   inner{ 1 };
        int64_t   block_elems{ 1 };
        int64_t   stage_input_elems{ 1 };
        int64_t   stage_output_elems{ 1 };
        SpineDims outer_shape;
        SpineDims outer_output_stride;
    };

    int64_t input_output_byte_size{ 0 };
    int64_t input_numel{ 0 };
    bool    identity_tile{ false };

    SpineDims                  input_shape;
    SpineDims                  output_shape;
    SpineDims                  repeats;
    std::vector<RepeatSegment> repeat_segments;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) final;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) final;
};

}  // namespace spacemit::operators
