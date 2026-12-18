// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace common {

inline std::vector<int64_t> YoloDecodeOutputShape(const std::array<std::vector<int64_t>, 6> & dims,
                                                 int64_t c, int64_t g, bool position_major, bool require_static) {
    const auto require = [](bool condition, const char * message) {
        if (!condition) throw std::invalid_argument(std::string("pd_op.yolo_decode: ") + message);
    };
    require(c > 0, "classnum is required and must be positive");
    require(g > 0 && g % 2 == 0, "gridnum must be a positive even number");
    require(c <= std::numeric_limits<int64_t>::max() - g, "output channels overflow");
    for (const auto & shape : dims) {
        for (auto extent : shape) require((!require_static && extent < 0) || extent > 0, "requires positive static dimensions");
    }
    const auto equal = [](int64_t a, int64_t b) { return a < 0 || b < 0 || a == b; };
    const auto & raw = dims[0];
    const auto & weight = dims[1];
    require(raw.size() == 3, "raw must have rank three");
    require(weight.size() == 4 && equal(weight[0], 1) && equal(weight[2], 1) && equal(weight[3], 1),
            "projection must be [1, X, 1, 1]");
    require(weight[1] <= (std::numeric_limits<int64_t>::max() - c) / g, "input channels overflow");
    const int64_t channels = raw[position_major ? 2 : 1];
    const int64_t features = raw[position_major ? 1 : 2];
    require(weight[1] < 0 || equal(channels, g * weight[1] + c), "raw channels must equal gridnum * X + classnum");
    require(channels < 0 || (channels > c && (channels - c) % g == 0), "raw channels must encode a positive projection width");
    int64_t known_batch = raw[0], known_features = features;
    const auto constrain = [&](int64_t value, int64_t & dimension) {
        if (value < 0 || value == 1) return;
        require(dimension < 0 || dimension == value, "broadcast tensors have inconsistent known dimensions");
        if (dimension < 0) dimension = value;
    };
    // The offsets, the scale and the output all index the position axis the same
    // way the raw does, so F is the one extent every tensor agrees on.
    for (size_t i : {size_t{2}, size_t{3}}) {
        const auto & offset = dims[i];
        require(offset.size() == 3 && (offset[0] == 1 || equal(offset[0], raw[0])) && equal(offset[1], g / 2) &&
                    (offset[2] == 1 || equal(offset[2], features)), "offset must be [1 or N, G/2, 1 or F]");
        constrain(offset[0], known_batch);
        constrain(offset[2], known_features);
    }
    require(dims[4].size() == 1 && equal(dims[4][0], 1), "divisor must be [1]");
    require(dims[5].size() == 2 && equal(dims[5][0], 1) && (dims[5][1] == 1 || equal(dims[5][1], features)),
            "scale must be [1, 1 or F]");
    constrain(dims[5][1], known_features);
    return {known_batch, g + c, known_features};
}

}  // namespace common
