// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace common {

// Shared static ONNX geometry for capability, import and inference. Activations
// are channel-last, weights IO[spatial]; pads contain leading then trailing axes. This
// metadata has no target, storage or kernel-block dependencies.
struct ConvTransposeGeometry {
    std::vector<int64_t> kernel, strides, dilations, output_padding, pads, output_shape;
    int64_t groups{ 1 };
};

inline bool ResolveConvTransposeGeometry(const std::vector<int64_t> & input,
                                            const std::vector<int64_t> & weight,
                                            const std::vector<int64_t> & strides,
                                            const std::vector<int64_t> & dilations,
                                            const std::vector<int64_t> & pads,
                                            const std::vector<int64_t> & output_padding,
                                            const std::vector<int64_t> & output_size,
                                            int64_t groups, const std::string & auto_pad,
                                            ConvTransposeGeometry * result,
                                            bool allow_dynamic = false) {
    const size_t rank = input.size() >= 2 ? input.size() - 2 : 0;
    if (!result || rank < 1 || rank > 3 || weight.size() != input.size() || groups <= 0 ||
        (!strides.empty() && strides.size() != rank) || (!dilations.empty() && dilations.size() != rank) ||
        (!pads.empty() && pads.size() != rank && pads.size() != 2 * rank) ||
        (!output_padding.empty() && output_padding.size() != rank) ||
        (!output_size.empty() && output_size.size() != rank)) return false;
    const auto limit = std::numeric_limits<int64_t>::max();
    {
        int64_t count = 1;
        for (auto dim : weight) {
            if (dim <= 0 || count > limit / dim) return false;
            count *= dim;
        }
    }
    if (input.back() <= 0 || input.back() != weight[0] || input.back() % groups != 0 || weight[1] > limit / groups)
        return false;
    {
        int64_t count = 1;
        for (size_t i = 0; i < input.size(); ++i) {
            const auto dim = input[i];
            if (dim < 0) {
                if (!allow_dynamic || i == input.size() - 1) return false;
                continue;
            }
            if (dim == 0 || count > limit / dim) return false;
            count *= dim;
        }
    }
    const bool same_upper = auto_pad == "SAME_UPPER", same_lower = auto_pad == "SAME_LOWER";
    if (!auto_pad.empty() && auto_pad != "NOTSET" && auto_pad != "VALID" && !same_upper && !same_lower)
        return false;
    ConvTransposeGeometry geometry;
    geometry.kernel.resize(rank);
    geometry.strides.resize(rank);
    geometry.dilations.resize(rank);
    geometry.output_padding.resize(rank);
    geometry.pads.resize(rank * 2);
    geometry.output_shape.resize(rank + 2);
    geometry.groups = groups;
    geometry.output_shape.front() = input.front();
    geometry.output_shape.back() = weight[1] * groups;
    for (size_t axis = 0; axis < rank; ++axis) {
        const auto k = weight[axis + 2], s = strides.empty() ? 1 : strides[axis];
        const auto d = dilations.empty() ? 1 : dilations[axis];
        const auto adj = output_padding.empty() ? 0 : output_padding[axis];
        // ONNX permits an adjustment smaller than stride OR dilation.
        if (s <= 0 || d <= 0 || adj < 0 || (adj >= s && adj >= d)) return false;
        int64_t head = pads.empty() ? 0 : pads[axis];
        int64_t tail = pads.empty() ? 0 : pads[pads.size() == rank ? axis : axis + rank];
        if (head < 0 || tail < 0) return false;
        if (k - 1 > (limit - 1) / d) return false;
        const auto in = input[axis + 1];
        if (in < 0) {
            int64_t requested = -1;
            if (!output_size.empty()) {
                requested = output_size[axis];
                if (requested <= 0) return false;
            }
            if (auto_pad == "VALID" || same_upper || same_lower) {
                head = tail = 0;
            }
            geometry.kernel[axis] = k;
            geometry.strides[axis] = s;
            geometry.dilations[axis] = d;
            geometry.pads[axis] = head;
            geometry.pads[axis + rank] = tail;
            geometry.output_padding[axis] = adj;
            geometry.output_shape[axis + 1] = requested;
            continue;
        }
        if (in - 1 > limit / s) return false;
        const int64_t effective_kernel = (k - 1) * d + 1;
        const int64_t input_span = (in - 1) * s;
        if (input_span > limit - effective_kernel || input_span + effective_kernel > limit - adj) return false;
        const int64_t natural = input_span + effective_kernel + adj;
        int64_t requested = 0;
        if (!output_size.empty()) {
            requested = output_size[axis];
            if (requested <= 0) return false;
        } else if (same_upper || same_lower) {
            if (in > limit / s) return false;
            requested = in * s;
        }
        if (requested) {
            // Match ORT's ComputeTotalPad: an output domain larger than the
            // natural extent adds uncovered output cells, not negative leading
            // padding that would shift every contribution.
            const int64_t total = std::max<int64_t>(0, natural - requested);
            const int64_t half = total / 2;
            head = same_upper ? half : total - half;
            tail = total - head;
        } else if (auto_pad == "VALID") {
            head = tail = 0;
        }
        if (!requested) {
            if (head > natural || tail >= natural - head) return false;
            requested = natural - head - tail;
        }
        geometry.kernel[axis] = k;
        geometry.strides[axis] = s;
        geometry.dilations[axis] = d;
        geometry.pads[axis] = head;
        geometry.pads[axis + rank] = tail;
        geometry.output_padding[axis] = adj;
        geometry.output_shape[axis + 1] = requested;
    }
    int64_t count = 1;
    for (auto dim : geometry.output_shape) {
        if (dim < 0) {
            if (!allow_dynamic) return false;
            continue;
        }
        if (dim == 0 || count > limit / dim) return false;
        count *= dim;
    }
    *result = geometry;
    return true;
}

// Compatibility entry for the existing two-dimensional TileCompiler consumer.
using ConvTranspose2DGeometry = ConvTransposeGeometry;
inline bool ResolveConvTranspose2DGeometry(const std::vector<int64_t> & input,
    const std::vector<int64_t> & weight, const std::vector<int64_t> & strides,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & pads,
    const std::vector<int64_t> & output_padding, const std::vector<int64_t> & output_size,
    int64_t groups, const std::string & auto_pad, ConvTranspose2DGeometry * result) {
    return input.size() == 4 && ResolveConvTransposeGeometry(input, weight, strides, dilations,
        pads, output_padding, output_size, groups, auto_pad, result);
}
}  // namespace common
