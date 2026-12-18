// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "utils/utils.h"

namespace cinn::common {

inline bool SamePadding(const std::string & algorithm) {
    return algorithm == "SAME" || algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER";
}

// Shared by Conv, Pool and the producer of an expanded convolution window.
// Return false if the input or kernel extent is still symbolic.
inline bool ResolveSamePadding(int64_t input, int64_t kernel, int64_t stride, int64_t dilation,
                               bool lower, int64_t & output, int64_t & begin, int64_t & end) {
    const auto limit = std::numeric_limits<int64_t>::max();
    if (stride <= 0 || dilation <= 0 || kernel == 0 || (kernel > 0 && kernel - 1 > (limit - 1) / dilation))
        SPINE_THROW_INVALID_ARGUMENT("Invalid SAME window geometry");
    if (input < 0 || kernel < 0) return false;
    const auto effective = (kernel - 1) * dilation + 1;
    output = input / stride + (input % stride != 0);
    // Avoid overflowing (output - 1) * stride + effective near INT64_MAX.
    const auto remainder = input % stride;
    const auto total = !output ? int64_t{0} : std::max<int64_t>(0, effective - (remainder ? remainder : stride));
    begin = total / 2 + (lower && total % 2);
    end = total - begin;
    return true;
}

// Shared by semantic/algorithm shape inference and native runtime scheduling.
// Negative input extents stay symbolic; rank and window attributes are concrete.
struct PoolNdGeometry {
    std::vector<int64_t> output;
    std::vector<int64_t> paddings;
};

inline PoolNdGeometry ResolvePoolNdGeometry(const std::vector<int64_t> & input,
                                            const std::vector<int64_t> & kernel,
                                            const std::vector<int64_t> & strides,
                                            const std::vector<int64_t> & paddings,
                                            const std::vector<int64_t> & dilations,
                                            bool                         ceil_mode,
                                            const std::string &          algorithm) {
    const auto rank = input.size();
    if (rank < 1 || rank > 3 || (!kernel.empty() && kernel.size() != rank) ||
        (!strides.empty() && strides.size() != rank) || (!dilations.empty() && dilations.size() != rank) ||
        (!paddings.empty() && paddings.size() != rank && paddings.size() != 2 * rank)) {
        SPINE_THROW_INVALID_ARGUMENT("PoolND requires one to three spatial axes and consistent window attributes");
    }
    const bool same = SamePadding(algorithm);
    if (!same && algorithm != "NOTSET" && algorithm != "EXPLICIT" && algorithm != "VALID") {
        SPINE_THROW_INVALID_ARGUMENT("unsupported PoolND padding algorithm: {}", algorithm);
    }
    PoolNdGeometry result{ std::vector<int64_t>(rank, -1), std::vector<int64_t>(rank * 2, 0) };
    const auto limit = std::numeric_limits<int64_t>::max();
    for (size_t axis = 0; axis < rank; ++axis) {
        const auto k        = kernel.empty() ? 1 : kernel[axis];
        const auto stride   = strides.empty() ? 1 : strides[axis];
        const auto dilation = dilations.empty() ? 1 : dilations[axis];
        auto       begin    = paddings.empty() ? 0 : paddings[axis];
        auto       end      = paddings.empty() ? 0 : paddings[paddings.size() == rank ? axis : axis + rank];
        if (k <= 0 || stride <= 0 || dilation <= 0 || begin < 0 || end < 0 || (k - 1) > (limit - 1) / dilation ||
            begin > limit - end) {
            SPINE_THROW_INVALID_ARGUMENT("invalid or overflowing PoolND window geometry");
        }
        const auto effective = (k - 1) * dilation + 1;
        if (algorithm == "VALID" || same) {
            begin = end = 0;
        }
        if (input[axis] >= 0) {
            if (same) {
                ResolveSamePadding(input[axis], k, stride, dilation, algorithm == "SAME_LOWER",
                                   result.output[axis], begin, end);
            } else {
                if (input[axis] > limit - begin - end) {
                    SPINE_THROW_OVERFLOW("PoolND padded extent overflows");
                }
                const auto numerator = input[axis] + begin + end - effective;
                const auto divided   = numerator / stride;
                const auto rounded   = divided + (ceil_mode ? (numerator % stride > 0) : -(numerator % stride < 0));
                auto       size      = std::max<int64_t>(0, rounded + 1);
                if (ceil_mode) {
                    const auto covered = input[axis] + begin;
                    size               = std::min(size, covered / stride + (covered % stride != 0));
                }
                result.output[axis] = size;
            }
        }
        result.paddings[axis]     = begin;
        result.paddings[axis + rank] = end;
    }
    return result;
}
// Preserve the existing two-axis entry point and validation for current consumers.
using Pool2dGeometry = PoolNdGeometry;
inline Pool2dGeometry ResolvePool2dGeometry(const std::vector<int64_t> & input,
                                           const std::vector<int64_t> & kernel,
                                           const std::vector<int64_t> & strides,
                                           const std::vector<int64_t> & paddings,
                                           const std::vector<int64_t> & dilations,
                                           bool ceil_mode, const std::string & algorithm) {
    SPINE_EXPECT(input.size() == 2, "Pool2D requires two spatial axes");
    return ResolvePoolNdGeometry(input, kernel, strides, paddings, dilations, ceil_mode, algorithm);
}
}  // namespace cinn::common
