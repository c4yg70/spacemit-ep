// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mlir::speir::spekernel_ext {
// Only the final integer rounding is mode independent. Normalization retains
// the caller's floating environment, as in existing SPE average kernels.
inline int8_t QuantizePoolNdInt8(float normalized, int32_t zero_point) {
    if (std::isnan(normalized)) {
        normalized = 0;
    }
    const double value    = std::clamp(static_cast<double>(normalized), -128.0 - zero_point, 127.0 - zero_point);
    const double lower    = std::floor(value);
    const double fraction = value - lower;
    const auto   integer  = static_cast<int32_t>(lower);
    const auto   rounded  = integer + (fraction > .5 || (fraction == .5 && integer % 2 != 0));
    return static_cast<int8_t>(rounded + zero_point);
}
}  // namespace mlir::speir::spekernel_ext
