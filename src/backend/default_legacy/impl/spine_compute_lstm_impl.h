// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineLstmImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;
    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

    void PackOnnxWeights(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl);

    float * w_f32_{ nullptr };
    float * r_f32_{ nullptr };

    int64_t seq_length_{ 0 };
    int64_t batch_size_{ 0 };
    int64_t input_size_{ 0 };
    int64_t hidden_size_{ 0 };
    int64_t gate_size_{ 0 };
    int64_t packed_input_size_{ 0 };
    int64_t packed_hidden_size_{ 0 };

    int64_t xw_offset_{ 0 };
    int64_t h_offset_{ 0 };
    int64_t c_offset_{ 0 };
    int64_t hr_offset_{ 0 };
    int64_t x_f32_offset_{ 0 };
    int64_t bias_f32_offset_{ 0 };
    bool    io_is_f16_{ false };
};

}  // namespace spacemit::operators
