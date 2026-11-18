// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_compute_dispatch.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

class SpineGroupNormalizationImpl : public SpineComputeDispatch {
  public:
    using SpineComputeDispatch::SpineComputeDispatch;

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;

    bool Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * op) override;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override;

  private:
    // Reduce kernel: compute partial sum and sum_sq for each thread (per-channel)
    using ReduceKernel = void (*)(void *  input_ptr,
                                  int64_t input_offset,
                                  int64_t input_stride,
                                  void *  sum_ptr,
                                  void *  sum_sq_ptr,
                                  int64_t spatial_start,
                                  int64_t spatial_end,
                                  int64_t channel_start,
                                  int64_t channel_end);

    // Norm kernel: apply normalization with per-channel mean/inv_std, scale and bias
    using NormKernel = void (*)(void *  input_ptr,
                                int64_t input_offset,
                                int64_t input_stride,
                                void *  output_ptr,
                                int64_t output_offset,
                                int64_t output_stride,
                                float * mean_ptr,
                                float * inv_std_ptr,
                                void *  scale_ptr,
                                void *  bias_ptr,
                                int64_t spatial_start,
                                int64_t spatial_end,
                                int64_t channel_start,
                                int64_t channel_end);

    ReduceKernel reduce_kernel_{ nullptr };
    NormKernel   norm_kernel_{ nullptr };

    // Shape information
    int64_t batch_size_{ 0 };
    int64_t channels_{ 0 };
    int64_t num_groups_{ 1 };
    int64_t channels_per_group_{ 0 };
    int64_t spatial_size_{ 0 };
    int64_t input_byte_size_{ 0 };
    float   epsilon_{ 1e-5f };

    // Whether scale/bias is per-channel (opset 21) or per-group (opset 18)
    bool scale_per_channel_{ true };
};

}  // namespace spacemit::operators
