// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spe_kernel_ext_utils.h"
#include <array>

namespace mlir::speir::spekernel_ext {
struct Resize3dTaps {
    std::array<int64_t, 8> offsets;
    std::array<float, 8>   weights;
};

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode>
Resize3dTaps Resize3dLinearTaps(const std::array<int64_t, 3> & at,
                                const std::array<int64_t, 3> & i_full,
                                const std::array<int64_t, 3> & o_full,
                                const std::array<int64_t, 3> & i_view,
                                const std::array<int64_t, 3> & i_origin,
                                const std::array<int64_t, 3> & strides) {
    std::array<std::array<int64_t, 2>, 3> indices;
    std::array<float, 3>                  fraction;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        const auto lo  = ResizeFloorDiv(num, den);
        indices[axis]  = { ResizeClampView(lo, i_origin[axis], i_view[axis]),
                           ResizeClampView(lo + 1, i_origin[axis], i_view[axis]) };
        fraction[axis] = float(num - lo * den) / float(den);
    }
    Resize3dTaps result{};
    for (size_t tap = 0; tap < 8; ++tap) {
        float weight = 1;
        for (size_t axis = 0; axis < 3; ++axis) {
            const size_t high = (tap >> (2 - axis)) & 1;
            result.offsets[tap] += indices[axis][high] * strides[axis];
            weight *= high ? fraction[axis] : 1 - fraction[axis];
        }
        result.weights[tap] = weight;
    }
    return result;
}

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode, spe_resize2d_nearest_mode nearest>
int64_t Resize3dNearestOffset(const std::array<int64_t, 3> & at,
                              const std::array<int64_t, 3> & i_full,
                              const std::array<int64_t, 3> & o_full,
                              const std::array<int64_t, 3> & i_view,
                              const std::array<int64_t, 3> & i_origin,
                              const std::array<int64_t, 3> & strides) {
    int64_t offset = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        offset += ResizeClampView(ResizeNearestIndex<nearest>(num, den), i_origin[axis], i_view[axis]) * strides[axis];
    }
    return offset;
}
}  // namespace mlir::speir::spekernel_ext
