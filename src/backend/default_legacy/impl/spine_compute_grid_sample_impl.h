// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_grid_sample.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

struct SpineGridSampleImpl : SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    using LoadInputValueFn   = float (*)(void * data, int64_t offset);
    using LoadGridValueFn    = float (*)(void * data, int64_t offset);
    using StoreOutputValueFn = void (*)(void * data, int64_t offset, float value);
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

    LoadInputValueFn   load_input_value_fn_{ nullptr };
    LoadGridValueFn    load_grid_value_fn_{ nullptr };
    StoreOutputValueFn store_output_value_fn_{ nullptr };
    GridSampleMode     mode_{ GridSampleMode::Bilinear };
    bool               align_corners_{ false };
    int64_t            batch_{ 0 };
    int64_t            input_h_{ 0 };
    int64_t            input_w_{ 0 };
    int64_t            output_h_{ 0 };
    int64_t            output_w_{ 0 };
    int64_t            channels_{ 0 };
    int64_t            input_hw_{ 0 };
    int64_t            output_hw_{ 0 };
};

}  // namespace spacemit::operators
