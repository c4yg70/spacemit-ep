// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "paddle/common/enforce.h"

namespace common::conv_transpose {

// Raw tensor bytes can fit while blocked weights, scratch, or traffic cannot.
// Keep the init shape and scheduled storage arithmetic on the same contract.
inline int64_t CheckedProduct(std::initializer_list<int64_t> factors, const char * quantity) {
    int64_t result = 1;
    for (const int64_t factor : factors) {
        PADDLE_ENFORCE_GE(factor, 0, errors::InvalidArgument("ConvTranspose %s must be nonnegative", quantity));
        PADDLE_ENFORCE_EQ(factor == 0 || result <= std::numeric_limits<int64_t>::max() / factor, true,
                          errors::ResourceExhausted("ConvTranspose %s exceeds the int64 storage/cost range", quantity));
        result *= factor;
    }
    return result;
}

inline int64_t CheckedSum(std::initializer_list<int64_t> terms, const char * quantity) {
    int64_t result = 0;
    for (const int64_t term : terms) {
        PADDLE_ENFORCE_GE(term, 0, errors::InvalidArgument("ConvTranspose %s must be nonnegative", quantity));
        PADDLE_ENFORCE_LE(term, std::numeric_limits<int64_t>::max() - result,
                          errors::ResourceExhausted("ConvTranspose %s exceeds the int64 storage/cost range", quantity));
        result += term;
    }
    return result;
}

inline int64_t CeilDiv(int64_t value, int64_t divisor) {
    PADDLE_ENFORCE_EQ(value >= 0 && divisor > 0, true,
                      errors::InvalidArgument("ConvTranspose ceil division requires nonnegative size and positive block"));
    return value / divisor + int64_t(value % divisor != 0);
}

inline int64_t RoundUp(int64_t value, int64_t block, const char * quantity) {
    return CheckedProduct({CeilDiv(value, block), block}, quantity);
}

}  // namespace common::conv_transpose
