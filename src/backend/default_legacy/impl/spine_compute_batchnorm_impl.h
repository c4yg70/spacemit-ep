// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_compute_dispatch.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

class SpineBatchNormImpl : public SpineComputeDispatch {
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
    // Kernel function pointer for BatchNorm computation
    // BatchNorm formula: output = scale * (input - mean) / sqrt(var + epsilon) + bias
    // Which can be rewritten as: output = scale * inv_std * input + (bias - scale * inv_std * mean)
    // Where inv_std = 1 / sqrt(var + epsilon)
    // So we precompute: alpha = scale * inv_std, beta = bias - scale * inv_std * mean
    // And the kernel becomes: output = alpha * input + beta
    using BatchNormKernel = void (*)(void *  input_ptr,
                                     int64_t input_offset,
                                     int64_t input_stride,
                                     void *  output_ptr,
                                     int64_t output_offset,
                                     int64_t output_stride,
                                     void *  alpha_ptr,
                                     void *  beta_ptr,
                                     int64_t spatial_start,
                                     int64_t spatial_end,
                                     int64_t channel_start,
                                     int64_t channel_end);

    BatchNormKernel batchnorm_kernel_{ nullptr };

    // Shape information
    int64_t batch_size_{ 0 };
    int64_t channels_{ 0 };
    int64_t spatial_size_{ 0 };
    int64_t input_byte_size_{ 0 };
    float   epsilon_{ 1e-5f };

    // Precomputed coefficients buffer (stored in workspace)
    // alpha = scale * inv_std
    // beta = bias - scale * inv_std * mean
};

}  // namespace spacemit::operators
