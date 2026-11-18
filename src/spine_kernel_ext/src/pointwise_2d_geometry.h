// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <stdexcept>

namespace mlir::speir::spekernel_ext::pointwise_detail {
inline bool Empty(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    return rows == 0 || cols == 0;
}

inline int64_t BroadcastExtent(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    if (a == b) {
        return a;
    }
    if (a == 1) {
        return b;
    }
    if (b == 1) {
        return a;
    }
    throw std::invalid_argument("incompatible pointwise broadcast");
}

template <typename T> T * Row(void * base, int64_t offset, int64_t stride, int64_t row) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(base) + offset + row * stride);
}
}  // namespace mlir::speir::spekernel_ext::pointwise_detail
