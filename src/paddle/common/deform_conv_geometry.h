// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace common {

// The normalized geometry uses ONNX begin/end padding order. X, offset and Y
// share the activation layout; the original filter is always OIHW.
struct DeformConvGeometry {
    std::vector<int64_t> kernel, strides{ 1, 1 }, pads{ 0, 0, 0, 0 }, dilations{ 1, 1 };

    std::vector<int64_t> Output(const std::vector<int64_t> & x,
                                const std::vector<int64_t> & offset,
                                int64_t                      channels,
                                bool                         nhwc) const {
        const auto fits = [](const std::vector<int64_t> & dims) {
            // Level 0 can promote every FP16 operand to FP32.
            int64_t bytes = 4;
            for (auto d : dims) {
                if (d <= 0 || d > INT64_MAX / bytes) {
                    return false;
                }
                bytes *= d;
            }
            return true;
        };
        if (x.size() != 4 || offset.size() != 4 || kernel.size() != 2 || strides.size() != 2 || pads.size() != 4 ||
            dilations.size() != 2 || !fits(x) || !fits(offset)) {
            return {};
        }
        const int c = nhwc ? 3 : 1, h = nhwc ? 1 : 2;
        if (!fits({ channels, x[c], kernel[0], kernel[1] }) || offset[0] != x[0] ||
            offset[c] != 2 * kernel[0] * kernel[1]) {
            return {};
        }
        for (int i = 0; i < 2; ++i) {
            const auto dim = x[h + i], before = pads[i], after = pads[i + 2], dilation = dilations[i];
            if (before < 0 || after < 0 || before > INT64_MAX - dim || after > INT64_MAX - dim - before ||
                strides[i] <= 0 || dilation <= 0 || kernel[i] - 1 > (INT64_MAX - 1) / dilation) {
                return {};
            }
            const auto span = dim + before + after, extent = (kernel[i] - 1) * dilation + 1;
            if (span < extent || offset[h + i] != (span - extent) / strides[i] + 1) {
                return {};
            }
        }
        auto y = offset;
        y[c]   = channels;
        return fits(y) ? y : std::vector<int64_t>{};
    }
};

}  // namespace common
