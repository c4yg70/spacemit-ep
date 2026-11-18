// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"

namespace mlir::speir::spekernel_ext {

struct QuantizedAverageParams {
    float   scale;
    int64_t colsum;
};

// valid_count excludes padding; divisor may include it. Keep multiplication
// separate from zero-point addition so ties round before the output offset.
inline QuantizedAverageParams PrepareQuantizedAverage(int64_t valid_count,
                                                      int64_t divisor,
                                                      float   in_scale,
                                                      int32_t in_zp,
                                                      float   out_scale = 1.0f) {
    return { divisor ? (in_scale / static_cast<float>(divisor)) / out_scale : 0.0f,
             valid_count * static_cast<int64_t>(in_zp) };
}

// Saturate before the integer conversion, including infinite arithmetic
// results. NaN has no real-domain ordering and maps to the encoded zero.
inline int8_t QuantizeInt8(float normalized, int32_t zero_point, int32_t minimum = -128, int32_t maximum = 127) {
    const float rounded = std::isnan(normalized) ? 0.0f : std::nearbyintf(normalized);
    const float shifted = rounded + static_cast<float>(zero_point);
    const float lower   = static_cast<float>(std::clamp(minimum, -128, 127));
    const float upper   = static_cast<float>(std::clamp(maximum, -128, 127));
    return static_cast<int8_t>(std::min(std::max(shifted, lower), upper));
}

// The epilogue pointers already address this call's channel block. Dense
// callers use byte block strides to select that block; DW/MV index its lanes.
inline int8_t RequantizeAccumulator(int64_t                                                      accumulator,
                                    int64_t                                                      channel,
                                    const mlir::speir::spekernel::spe_epilogue_params_t<float> & epilogue,
                                    const float * bias_override = nullptr) {
    const auto &  p          = epilogue.parameters;
    const int64_t correction = p.MMT4D.cols_sum ? p.MMT4D.cols_sum[channel] : 0;
    const float * bias       = bias_override ? bias_override : p.AddBias.bias;
    const float   normalized = static_cast<float>(accumulator + correction) * p.ReQuantAndDeQuant.scale[channel] +
                             (bias ? bias[channel] : 0.0f);
    return QuantizeInt8(normalized, p.ReQuantAndDeQuant.zero_point, p.MinMaxClip.min_value, p.MinMaxClip.max_value);
}

}  // namespace mlir::speir::spekernel_ext
