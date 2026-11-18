// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace common {
struct SliceRange {
    int64_t start;
    int64_t end;
    int64_t size;
};

// ONNX raw bounds and already-canonical positive bounds share this rule.
// Negative steps use INT64_MIN as the open lower-end sentinel; avoid negating
// INT64_MIN or adding step-1 when computing the ceil-divided extent.
inline SliceRange NormalizeSliceRange(int64_t dim, int64_t start, int64_t end, int64_t step) {
    if (dim < 0 || step == 0) throw std::invalid_argument("Slice requires a concrete extent and nonzero step");
    if (dim == 0) return {0, 0, 0};
    if (start < 0) start += dim;
    if (end < 0) end += dim;
    start = std::clamp<int64_t>(start, 0, step > 0 ? dim : dim - 1);
    end = std::clamp<int64_t>(end, step > 0 ? 0 : -1, step > 0 ? dim : dim - 1);
    const uint64_t span = step > 0 ? std::max<int64_t>(0, end - start) : std::max<int64_t>(0, start - end);
    const uint64_t magnitude = step > 0 ? static_cast<uint64_t>(step) : static_cast<uint64_t>(-(step + 1)) + 1;
    return {start, end, static_cast<int64_t>(span / magnitude + (span % magnitude != 0))};
}
}  // namespace common
