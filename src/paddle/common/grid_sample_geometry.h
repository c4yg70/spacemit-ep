// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace common {

// Only X and Y follow the source layout. The grid always ends in (x, y).
template <typename Dim>
std::vector<Dim> GridSampleOutputShape(const std::vector<Dim> & x, const std::vector<Dim> & grid, bool channels_last) {
    return channels_last ? std::vector<Dim>{x[0], grid[1], grid[2], x[3]} :
                           std::vector<Dim>{x[0], x[1], grid[1], grid[2]};
}

inline bool GridSampleShapeFits(const std::vector<int64_t> & shape, int64_t element_bytes, bool require_static) {
    if (shape.size() != 4 || element_bytes <= 0) return false;
    int64_t bytes = element_bytes;
    for (auto extent : shape) {
        if (extent < 0 && !require_static) continue;
        if (extent <= 0 || extent > INT64_MAX / bytes) return false;
        bytes *= extent;
    }
    return true;
}

// An empty result denotes unsupported geometry; a valid 2D sample has rank four.
inline std::vector<int64_t> ResolveGridSampleShape(const std::vector<int64_t> & x, const std::vector<int64_t> & grid,
                                                   bool channels_last, int64_t x_bytes, int64_t grid_bytes,
                                                   bool require_static) {
    if (!GridSampleShapeFits(x, x_bytes, require_static) || !GridSampleShapeFits(grid, grid_bytes, require_static) ||
        (grid[3] >= 0 && grid[3] != 2) || (x[0] >= 0 && grid[0] >= 0 && x[0] != grid[0])) return {};
    auto output = GridSampleOutputShape(x, grid, channels_last);
    if (x[0] < 0) output[0] = grid[0];
    return GridSampleShapeFits(output, x_bytes, require_static) ? output : std::vector<int64_t>{};
}

}  // namespace common
