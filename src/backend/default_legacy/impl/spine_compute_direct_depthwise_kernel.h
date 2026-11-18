// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI
#pragma once

#include "utils/utils.h"

#include "spe_kernel_data_types.h"

namespace mlir::speir::spekernel {

using spe_direct_depthwise_conv2d_dyn_s8f32_function_def = void (*)(const int8_t *,
                                                                    const int8_t *,
                                                                    float *,
                                                                    const std::array<int64_t, 2> &,
                                                                    const std::array<int64_t, 2> &,
                                                                    const std::array<int64_t, 2> &,
                                                                    const std::array<int64_t, 2> &,
                                                                    const std::array<int64_t, 2> &,
                                                                    const std::array<int64_t, 4> &,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int32_t,
                                                                    void *);

using spe_direct_depthwise_convtranspose2d_f32_function_def = void (*)(const float *,
                                                                       const float *,
                                                                       float *,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 4> &,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);

using spe_direct_depthwise_convtranspose2d_f16_function_def = void (*)(const _spe_fp16_ *,
                                                                       const _spe_fp16_ *,
                                                                       _spe_fp16_ *,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 2> &,
                                                                       const std::array<int64_t, 4> &,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);

spe_direct_depthwise_conv2d_dyn_s8f32_function_def get_spe_direct_depthwise_conv2d_dyn_s8f32_function(uint64_t march);

spe_direct_depthwise_convtranspose2d_f32_function_def get_spe_direct_depthwise_convtranspose2d_f32_function(
    uint64_t march);

spe_direct_depthwise_convtranspose2d_f16_function_def get_spe_direct_depthwise_convtranspose2d_f16_function(
    uint64_t march);

}  // namespace mlir::speir::spekernel
