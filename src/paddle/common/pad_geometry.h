// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

namespace common {

enum class PadMode { kConstant, kEdge, kReflect, kUnsupported };

inline PadMode ParsePadMode(std::string_view mode) {
    if (mode == "constant") return PadMode::kConstant;
    if (mode == "edge") return PadMode::kEdge;
    if (mode == "reflect") return PadMode::kReflect;
    return PadMode::kUnsupported;
}

struct PadAxis {
    int64_t crop, prefix, retained, output;
};

inline bool ResolvePadAxis(int64_t input, int64_t begin, int64_t end, PadMode mode, PadAxis & axis) {
    if (mode == PadMode::kUnsupported || begin < INT32_MIN || begin > INT32_MAX || end < INT32_MIN ||
        end > INT32_MAX) {
        return false;
    }
    axis = { std::max(-begin, int64_t{ 0 }), std::max(begin, int64_t{ 0 }), -1, -1 };
    if (input < 0) return true;
    const auto crop_end = std::max(-end, int64_t{ 0 });
    if (axis.crop > input || crop_end > input - axis.crop) return false;
    axis.retained = input - axis.crop - crop_end;
    const auto suffix = std::max(end, int64_t{ 0 });
    const auto padding = axis.prefix + suffix;
    if (padding > INT64_MAX - axis.retained) return false;
    if (padding && ((mode == PadMode::kEdge && axis.retained == 0) ||
                    (mode == PadMode::kReflect && std::max(axis.prefix, suffix) >= axis.retained))) {
        return false;
    }
    axis.output = axis.retained + padding;
    return true;
}

inline bool PadOutputShape(const std::vector<int64_t> & input,
                           const std::vector<int64_t> & paddings,
                           PadMode                      mode,
                           std::vector<int64_t> &       output) {
    if (input.empty() || paddings.size() != 2 * input.size()) return false;
    output.resize(input.size());
    for (size_t d = 0; d < input.size(); ++d) {
        PadAxis axis;
        if (!ResolvePadAxis(input[d], paddings[2 * d], paddings[2 * d + 1], mode, axis)) return false;
        output[d] = axis.output;
    }
    return true;
}

}  // namespace common
