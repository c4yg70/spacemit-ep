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
        else if (da < 0 && db < 0) out[n - 1 - i] = -1;
        else if (da < 0) out[n - 1 - i] = db;
        else if (db < 0) out[n - 1 - i] = da;
        else throw std::invalid_argument("incompatible broadcast dimensions");
    }
    return out;
}

// A vector contributes only K. Its implicit M or N is removed from the result
// even when another, genuine batch or matrix axis also has extent one.
template <typename Dim, typename Broadcast, typename Equal>
std::vector<Dim> MatMulOutputDims(const std::vector<Dim> & lhs, const std::vector<Dim> & rhs,
                                  bool trans_a, bool trans_b, Broadcast broadcast, Equal require_equal) {
    if (lhs.empty() || rhs.empty() || lhs.size() > ::common::DDim::kMaxRank || rhs.size() > ::common::DDim::kMaxRank)
        throw std::invalid_argument("MatMul operand rank is outside the supported tensor rank range");
    const bool lhs_matrix = lhs.size() >= 2;
    const bool rhs_matrix = rhs.size() >= 2;
    require_equal(lhs[lhs.size() - (lhs_matrix && trans_a ? 2 : 1)],
                  rhs[rhs.size() - (rhs_matrix && !trans_b ? 2 : 1)]);
    const std::vector<Dim> lhs_batch(lhs.begin(), lhs.end() - (lhs_matrix ? 2 : 1));
    const std::vector<Dim> rhs_batch(rhs.begin(), rhs.end() - (rhs_matrix ? 2 : 1));
    auto output = broadcast(lhs_batch, rhs_batch);
    if (lhs_matrix) output.push_back(lhs[lhs.size() - (trans_a ? 1 : 2)]);
    if (rhs_matrix) output.push_back(rhs[rhs.size() - (trans_b ? 2 : 1)]);
    return output;
}

inline std::vector<int64_t> MatMulOutputDims(const std::vector<int64_t> & lhs, const std::vector<int64_t> & rhs,
                                             bool trans_a, bool trans_b) {
    return MatMulOutputDims(lhs, rhs, trans_a, trans_b, BroadcastDims, [](int64_t a, int64_t b) {
        if (a >= 0 && b >= 0 && a != b) throw std::invalid_argument("MatMul has inconsistent known contraction extents");
    });
}

inline bool IsFixedPositiveMatrix(const std::vector<int64_t> & shape) {
    return shape.size() == 2 && shape[0] > 0 && shape[1] > 0;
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
