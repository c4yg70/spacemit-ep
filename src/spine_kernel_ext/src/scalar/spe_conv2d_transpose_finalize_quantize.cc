// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include <algorithm>
#include <cmath>

namespace mlir::speir::spekernel_ext::scalar {
void spe_conv2d_transpose_finalize_quantize(const int32_t *        acc,
                                            const float *          bias,
                                            const float *          scale,
                                            int8_t *               output,
                                            std::array<int64_t, 2> output_size,
                                            std::array<int64_t, 2> acc_stride,
                                            std::array<int64_t, 2> output_stride,
                                            int64_t                channels,
                                            int8_t                 output_zero_point) {
    const float lower = -128 - static_cast<int32_t>(output_zero_point);
    const float upper = 127 - static_cast<int32_t>(output_zero_point);
    for (int64_t h = 0; h < output_size[0]; ++h) {
        for (int64_t w = 0; w < output_size[1]; ++w) {
            for (int64_t c = 0; c < channels; ++c) {
                // Preserve the separate F32 multiply and add under FP contraction.
                volatile float product = static_cast<float>(acc[h * acc_stride[0] + w * acc_stride[1] + c]) * scale[c];
                float          normalized = product + (bias ? bias[c] : 0.0f);
                normalized                = std::isnan(normalized) ? 0.0f : std::clamp(normalized, lower, upper);
                // The clamp makes the integer conversion safe even for infinity.
                // Explicit ties-to-even avoids depending on the ambient rounding mode.
                const float floored       = std::floor(normalized);
                const float fraction      = normalized - floored;
                int32_t     rounded       = static_cast<int32_t>(floored);
                rounded += fraction > 0.5f || (fraction == 0.5f && rounded % 2 != 0);
                output[h * output_stride[0] + w * output_stride[1] + c] =
                    static_cast<int8_t>(rounded + output_zero_point);
            }
        }
    }
}
}  // namespace mlir::speir::spekernel_ext::scalar
