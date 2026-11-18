// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shape helpers shared by infermeta and the CPU kernels.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <stdexcept>

#include "paddle/common/ddim.h"

namespace phi {

/// Broadcast two rank-1-aligned dim vectors (right-aligned, like numpy).
inline std::vector<int64_t> BroadcastDims(const std::vector<int64_t> & a,
                                          const std::vector<int64_t> & b) {
    const size_t n = std::max(a.size(), b.size());
    std::vector<int64_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
        const int64_t db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
        if (da == db || db == 1) out[n - 1 - i] = da;
        else if (da == 1) out[n - 1 - i] = db;
        else if (da < 0 || db < 0) out[n - 1 - i] = -1;
        else throw std::invalid_argument("incompatible broadcast dimensions");
    }
    return out;
}

/// Whether a dim is dynamic (negative, as Paddle/ONNX use -1).
inline bool IsDynamicDim(int64_t d) { return d < 0; }

/// Compute the output size of a conv/pool dimension.
/// `pad` is the TOTAL padding along the axis (begin + end); callers pass the sum
/// of the two ONNX pads entries for the axis, so asymmetric padding like
/// [0,0,1,1] (a 224->112 3x3 s2 conv) is counted correctly.
inline int64_t OutputSize(int64_t in, int64_t k, int64_t stride, int64_t pad, int64_t dilation) {
    return (in + pad - dilation * (k - 1) - 1) / stride + 1;
}

/// Total padding along one spatial axis from an ONNX pads vector
/// ([top, left, bottom, right] or a symmetric [ph, pw] pair). begin/end index
/// the [begin, end] entries of the 4-entry form.
inline int64_t PadTotal(const std::vector<int64_t> & pads, size_t begin, size_t end) {
    if (pads.size() > end) {
        return pads[begin] + pads[end];
    }
    if (pads.size() > begin) {
        return 2 * pads[begin];
    }
    return 0;
}

/// Normalize a (possibly negative) axis to [0, rank).
inline int64_t NormalizeAxis(int64_t axis, int64_t rank) {
    if (axis < 0) {
        axis += rank;
    }
    return axis;
}

}  // namespace phi
