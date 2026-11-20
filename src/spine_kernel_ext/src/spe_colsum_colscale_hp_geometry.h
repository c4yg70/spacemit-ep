// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mlir::speir::spekernel_ext::detail {

struct ColsumColscaleHpGeometry {
    int64_t channels;
    int64_t nc_per_group;
    int64_t reduction;
};

inline ColsumColscaleHpGeometry ValidateColsumColscaleHp(const std::array<int64_t, 5> &      shape,
                                                         int64_t                             in_nc_stride,
                                                         int64_t                             groups,
                                                         int64_t                             channels_per_group,
                                                         int64_t                             weight_scale_count,
                                                         const std::array<const void *, 6> & required_buffers) {
    if (groups <= 0 || channels_per_group <= 0 ||
        std::find(required_buffers.begin(), required_buffers.end(), nullptr) != required_buffers.end()) {
        throw std::invalid_argument("colsum_colscale_hp requires nonempty groups and parameter buffers");
    }
    for (const auto extent : shape) {
        if (extent <= 0) {
            throw std::invalid_argument("colsum_colscale_hp requires positive packed extents");
        }
    }
    const auto product = [](int64_t a, int64_t b) {
        if (a > std::numeric_limits<int64_t>::max() / b) {
            throw std::overflow_error("colsum_colscale_hp geometry exceeds int64");
        }
        return a * b;
    };
    const int64_t channels       = product(groups, channels_per_group);
    const int64_t nc_per_group   = 1 + (channels_per_group - 1) / shape[3];
    const int64_t reduction      = product(product(shape[1], shape[2]), shape[4]);
    const int64_t block_elements = product(reduction, shape[3]);
    if (shape[0] != product(groups, nc_per_group) || in_nc_stride < block_elements ||
        (weight_scale_count != 1 && weight_scale_count != channels)) {
        throw std::invalid_argument("colsum_colscale_hp packed groups, stride or scale count mismatch");
    }
    // Bound both positioned block offsets and the signed i64 reduction.
    (void) product(shape[0], in_nc_stride);
    if (reduction > std::numeric_limits<int64_t>::max() / 128) {
        throw std::overflow_error("colsum_colscale_hp reduction exceeds int64");
    }
    return { channels, nc_per_group, reduction };
}

}  // namespace mlir::speir::spekernel_ext::detail
