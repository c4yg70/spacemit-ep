// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <string>

#include "paddle/common/ddim.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool IsBitwiseOp(const std::string & op_type) {
    return op_type == "BitwiseNot" || op_type == "BitwiseAnd" || op_type == "BitwiseOr" || op_type == "BitwiseXor";
}

inline bool ResolveBitwise(const ::spacemit::framework::SpineNode & node) {
    using namespace ::spacemit::framework;
    namespace dtype     = ::spacemit::core::dtype;
    const auto & op     = node.OpType();
    const auto & domain = node.OpDomain();
    const bool   unary  = op == "BitwiseNot";
    if (!IsBitwiseOp(op) || (domain != kOnnxDomain && domain != kOnnxDomainAlias) || !node.Attributes().empty() ||
        node.InputCount() != (unary ? 1U : 2U) || node.OutputCount() != 1 || !node.InputPtr(0) ||
        !node.Input(0).Exists() || (!unary && (!node.InputPtr(1) || !node.Input(1).Exists())) || !node.OutputPtr(0) ||
        !node.Output(0).Exists()) {
        return false;
    }
    if (node.SinceVersion() != 0 && node.SinceVersion() < 18) {
        return false;
    }

    const auto lhs_dtype = DTypeForCapability(node.Input(0));
    const auto out_dtype = DTypeForCapability(node.Output(0));
    const bool integer =
        lhs_dtype == dtype::kInt8 || lhs_dtype == dtype::kUInt8 || lhs_dtype == dtype::kInt16 ||
        lhs_dtype == dtype::kUInt16 || lhs_dtype == dtype::kInt32 || lhs_dtype == dtype::kUInt32 ||
        lhs_dtype == dtype::kInt64 || lhs_dtype == dtype::kUInt64;
    if (!integer || out_dtype != lhs_dtype || (!unary && DTypeForCapability(node.Input(1)) != lhs_dtype)) {
        return false;
    }

    if (unary) {
        const auto shape = node.Input(0).Dim();
        if (!node.Input(0).HasKnownRank()) {
            return false;
        }
        if (shape.size() > ::common::DDim::kMaxRank) {
            return false;
        }
        return MatchesLogicalShape(node.Output(0), shape);
    }

    std::array<::spacemit::core::SpineDims, 2> shapes;
    size_t                                     rank = 0;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto & input = node.Input(i);
        shapes[i]          = input.Dim();
        if (!input.HasKnownRank()) {
            return false;
        }
        rank = std::max(rank, shapes[i].size());
    }
    if (rank > ::common::DDim::kMaxRank) {
        return false;
    }

    ::spacemit::core::SpineDims output(rank, 1);
    for (size_t axis = 0; axis < rank; ++axis) {
        int64_t extent  = 1;
        bool    dynamic = false;
        for (const auto & shape : shapes) {
            const auto leading = rank - shape.size();
            if (axis < leading) {
                continue;
            }
            const auto dim = shape[axis - leading];
            if (dim < 0) {
                dynamic = true;
            } else if (dim != 1) {
                if (extent != 1 && extent != dim) {
                    return false;
                }
                extent = dim;
            }
        }
        output[axis] = extent == 1 && dynamic ? ::spacemit::core::kSpineDynamicDim : extent;
    }
    return MatchesLogicalShape(node.Output(0), output);
}

}  // namespace onnxruntime::spacemit
