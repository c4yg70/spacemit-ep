// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>

namespace common::matmul_integer {

// Bound every centered byte, including an unknown runtime zero point.
inline int Magnitude(bool is_signed, bool has_zero, std::string_view zero_bytes) {
    const int lo = is_signed ? -128 : 0;
    const int hi = is_signed ? 127 : 255;
    if (!has_zero) return std::max(-lo, hi);
    if (zero_bytes.empty()) return hi - lo;
    int bound = 0;
    for (uint8_t code : zero_bytes) {
        const int zero = is_signed && code > 127 ? int(code) - 256 : int(code);
        bound = std::max({bound, hi - zero, zero - lo});
    }
    return bound;
}

// This also bounds partial sums under any reassociation by an FP32 matrix kernel.
inline bool ExactInFloat(int64_t reduction, int product_magnitude) {
    constexpr int64_t exact_integer = int64_t{1} << std::numeric_limits<float>::digits;
    return reduction > 0 && reduction <= exact_integer / product_magnitude;
}

}  // namespace common::matmul_integer
