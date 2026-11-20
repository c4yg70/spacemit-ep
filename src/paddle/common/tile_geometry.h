// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace common {

inline bool ResolveTileExtent(int64_t input, int64_t repeat, int64_t & output) {
    if (repeat < 0 || (input > 0 && repeat > INT64_MAX / input)) return false;
    output = input < 0 && repeat > 0 ? -1 : input * repeat;
    return true;
}

inline bool TileOutputShape(const std::vector<int64_t> & input,
                            const std::vector<int64_t> & repeats,
                            std::vector<int64_t> &       output) {
    if (input.size() != repeats.size()) return false;
    output.resize(input.size());
    for (size_t d = 0; d < input.size(); ++d) {
        if (!ResolveTileExtent(input[d], repeats[d], output[d])) return false;
    }
    return true;
}

}  // namespace common
