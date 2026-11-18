// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace common::conv_quantization {

// SPE requantization converts the rounded F32 epilogue to i32, adds the output
// zero point, and only then saturates to i8. Its MMT4D epilogue first converts
// the raw accumulator and integer row/column corrections to F32. Cancellation
// between those independently rounded terms need not equal the centered
// integer dot product, so bound their magnitudes separately. Frontend
// admission and runtime preparation use the same immutable-weight statistics
// and the same prepared F32 scale/bias parameters.
inline bool Int32RequantizationSafe(int64_t raw_weight_l1, int64_t centered_weight_sum, int64_t reduction,
                                    int32_t input_zero, int32_t weight_zero,
                                    float scale, float bias, int32_t output_zero) {
    if (raw_weight_l1 < 0 || reduction <= 0 || input_zero < -128 || input_zero > 127 ||
        weight_zero < -128 || weight_zero > 127 || output_zero < -128 || output_zero > 127 ||
        !std::isfinite(scale) || scale <= 0 || !std::isfinite(bias)) return false;
    const double raw_bound = 128.0 * raw_weight_l1;
    const double column_bound = std::abs(static_cast<double>(input_zero) * centered_weight_sum);
    const double row_bound = 128.0 * reduction * std::abs(weight_zero);
    // The kernels store each term as i32. DirectConv also adds the column
    // correction before converting to F32; cover that ordering as well.
    if (raw_bound + column_bound > std::numeric_limits<int32_t>::max() ||
        row_bound > std::numeric_limits<int32_t>::max()) return false;
    const float infinity = std::numeric_limits<float>::infinity();
    // Upward ULPs cover each integer conversion and subsequent addition,
    // including non-default rounding and fused multiply-add implementations.
    float upper = std::nextafter(static_cast<float>(raw_bound), infinity);
    const float column_upper = std::nextafter(static_cast<float>(column_bound), infinity);
    const float row_upper = std::nextafter(static_cast<float>(row_bound), infinity);
    upper = std::nextafter(upper + column_upper, infinity);
    upper = std::nextafter(upper + row_upper, infinity);
    upper = std::nextafter(upper * scale, infinity);
    upper = std::nextafter(upper + std::abs(bias), infinity);
    // nearbyint can increase magnitude by less than one. Reserve that margin
    // and the subsequent integer zero-point addition before the conversion.
    return std::isfinite(upper) && static_cast<double>(upper) + 1.0 + std::abs(output_zero) <=
                                       std::numeric_limits<int32_t>::max();
}

}  // namespace common::conv_quantization
