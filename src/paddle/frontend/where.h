// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>

#include "paddle/common/ddim.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool ResolveWhere(const ::spacemit::framework::SpineNode & node) {
    using namespace ::spacemit::framework;
    namespace dtype = ::spacemit::core::dtype;
    const auto & domain = node.OpDomain();
    if ((domain != kOnnxDomain && domain != kOnnxDomainAlias) ||
        (node.SinceVersion() != 0 && node.SinceVersion() < 9) || !node.Attributes().empty() ||
        node.InputCount() != 3 || node.OutputCount() != 1 || !node.Input(0).Exists() ||
        !node.Input(1).Exists() || !node.Input(2).Exists() || !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }

    const auto data_dtype = DTypeForCapability(node.Input(1));
    if (DTypeForCapability(node.Input(0)) != dtype::kBool || DTypeForCapability(node.Input(2)) != data_dtype ||
        DTypeForCapability(node.Output(0)) != data_dtype ||
        (data_dtype != dtype::kBool && data_dtype != dtype::kInt8 && data_dtype != dtype::kUInt8 &&
         data_dtype != dtype::kInt16 && data_dtype != dtype::kInt32 && data_dtype != dtype::kInt64 &&
         data_dtype != dtype::kFloat16 && data_dtype != dtype::kFloat32)) {
        return false;
    }

    std::array<::spacemit::core::SpineDims, 3> shapes;
    size_t rank = 0;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto & input = node.Input(i);
        shapes[i] = input.Dim();
        if (!input.HasKnownRank()) return false;
        rank = std::max(rank, shapes[i].size());
    }
    if (rank > ::common::DDim::kMaxRank) return false;

    ::spacemit::core::SpineDims output(rank, 1);
    for (size_t axis = 0; axis < rank; ++axis) {
        // Keep known non-unit extents even when another operand is symbolic,
        // so a symbol cannot hide a conflict between the other two operands.
        int64_t extent = 1;
        bool dynamic = false;
        for (const auto & shape : shapes) {
            const auto leading = rank - shape.size();
            if (axis < leading) continue;
            const auto dim = shape[axis - leading];
            if (dim < 0) {
                dynamic = true;
            } else if (dim != 1) {
                if (extent != 1 && extent != dim) return false;
                extent = dim;
            }
        }
        output[axis] = extent == 1 && dynamic ? ::spacemit::core::kSpineDynamicDim : extent;
    }
    return MatchesLogicalShape(node.Output(0), output);
}

}  // namespace onnxruntime::spacemit
