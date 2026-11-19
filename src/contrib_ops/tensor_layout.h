// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "spacemit_ep_core.h"

namespace mlir::speir::speoperator::tensor_detail {

inline uint64_t Magnitude(int64_t value) noexcept {
    return value < 0 ? uint64_t{ 0 } - uint64_t(value) : uint64_t(value);
}

// Whole operators accept positive extents and may accept scalar operands.
// Convert the tensor's element strides once for the private byte-pitch kernels.
template <size_t MaxRank>
bool ReadByteStrides(const DLTensor & tensor, int64_t (&pitches)[MaxRank], bool output = false) {
    if (!::spacemit::core::IsHostTensor(tensor) || tensor.ndim < 0 || size_t(tensor.ndim) > MaxRank ||
        (tensor.ndim && !tensor.shape)) {
        return false;
    }
    const int64_t width = ::spacemit::core::DTypeByteSize(tensor.dtype);
    if (!width) {
        return false;
    }
    constexpr uint64_t limit   = PTRDIFF_MAX;
    uint64_t           logical = width, before = 0, after = width;
    for (int32_t axis = tensor.ndim; axis-- > 0;) {
        const auto extent = tensor.shape[axis];
        if (extent <= 0 || logical > limit / uint64_t(extent)) {
            return false;
        }
        auto & pitch = pitches[axis];
        if (tensor.strides) {
            const auto elements = tensor.strides[axis];
            if (elements < INT64_MIN / width || elements > INT64_MAX / width) {
                return false;
            }
            pitch = elements * width;
        } else {
            pitch = static_cast<int64_t>(logical);
        }
        logical *= uint64_t(extent);
        auto &     side      = pitch < 0 ? before : after;
        const auto magnitude = Magnitude(pitch);
        if (extent > 1 && magnitude > (limit - before - after) / uint64_t(extent - 1)) {
            return false;
        }
        side += magnitude * uint64_t(extent - 1);
    }
    const auto address = reinterpret_cast<uintptr_t>(tensor.data);
    if (tensor.data && (before > address || after - 1 > UINTPTR_MAX - address)) {
        return false;
    }
    if (output) {
        std::array<size_t, MaxRank> axes{};
        for (int32_t axis = 0; axis < tensor.ndim; ++axis) {
            axes[axis] = axis;
        }
        std::sort(axes.begin(), axes.begin() + tensor.ndim,
                  [&](size_t a, size_t b) { return Magnitude(pitches[a]) < Magnitude(pitches[b]); });
        uint64_t occupied = width;
        for (int32_t i = 0; i < tensor.ndim; ++i) {
            const auto axis = axes[i];
            if (tensor.shape[axis] > 1) {
                const auto pitch = Magnitude(pitches[axis]);
                if (pitch < occupied) {
                    return false;
                }
                occupied += pitch * uint64_t(tensor.shape[axis] - 1);
            }
        }
    }
    return true;
}

}  // namespace mlir::speir::speoperator::tensor_detail
