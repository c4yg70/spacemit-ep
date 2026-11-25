// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_op_types.h"

namespace mlir::speir::spekernel_ext {
// Private modes shared by RVV kernels and the DefaultImpl staging adapter.
inline constexpr int64_t kUnaryQuantizeArithmetic  = 0;
inline constexpr int64_t kUnaryQuantizeAutoLookup  = 1;
inline constexpr int64_t kUnaryQuantizeForceLookup = 2;

inline bool UnaryQuantizeUsesLookup(spekernel::spe_unary_op op,
                                    int64_t                 precision_mode,
                                    int64_t                 rows,
                                    int64_t                 columns,
                                    int64_t                 vector_bytes) {
    if (vector_bytes != 128) {
        return false;
    }
    if (precision_mode == kUnaryQuantizeForceLookup) {
        return true;
    }
    if (precision_mode != kUnaryQuantizeAutoLookup) {
        return false;
    }
    if (columns >= 512) {
        return true;
    }
    // Swish amortizes a single table over the whole rectangle. Ordinary
    // Swish processes one e8,m1 vector of elements per arithmetic iteration.
    constexpr int64_t min_vector_work = 8;
    const int64_t     vectors_per_row = 1 + (columns - 1) / vector_bytes;
    return op == spekernel::spe_unary_op::Swish && rows >= 1 + (min_vector_work - 1) / vectors_per_row;
}
}  // namespace mlir::speir::spekernel_ext
