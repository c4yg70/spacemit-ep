// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <string>

#include "paddle/common/ddim.h"
#include "paddle/frontend/utils.h"

namespace onnxruntime::spacemit {

inline bool IsCompareOp(const std::string & op_type) {
    return op_type == "Equal" || op_type == "Greater" || op_type == "GreaterOrEqual" || op_type == "Less" ||
           op_type == "LessOrEqual";
}

inline bool ResolveCompare(const ::spacemit::framework::SpineNode & node) {
    using namespace ::spacemit::framework;
    namespace dtype     = ::spacemit::core::dtype;
    const auto & op     = node.OpType();
    const auto & domain = node.OpDomain();
    if (!IsCompareOp(op) || (domain != kOnnxDomain && domain != kOnnxDomainAlias) || !node.Attributes().empty() ||
        node.InputCount() != 2 || node.OutputCount() != 1 || !node.Input(0).Exists() || !node.Input(1).Exists() ||
        !node.OutputPtr(0) || !node.Output(0).Exists()) {
        return false;
    }
    const int min_opset = (op == "GreaterOrEqual" || op == "LessOrEqual") ? 12 : 7;
    if (node.SinceVersion() != 0 && node.SinceVersion() < min_opset) {
        return false;
    }

    const auto logical_dtype = [](const SpineTensor & tensor) {
        try {
            if (const auto * declared = tensor.GetDeclaredType()) {
                if (!declared->has_tensor_type()) return dtype::kUndefined;
                const auto type = declared->tensor_type().elem_type();
                return type == ONNX_NAMESPACE::TensorProto::BOOL ? dtype::kBool : SpineTensor::ConvertToDType(type);
            }
            return tensor.Type();
        } catch (const std::runtime_error &) {
            return dtype::kUndefined;
        }
    };

    const auto lhs_dtype = logical_dtype(node.Input(0));
    const auto rhs_dtype = logical_dtype(node.Input(1));
    const auto out_dtype = logical_dtype(node.Output(0));
    if (lhs_dtype != rhs_dtype) {
        return false;
    }
    const bool numeric = lhs_dtype == dtype::kFloat32 || lhs_dtype == dtype::kFloat16 || lhs_dtype == dtype::kFloat64 ||
                         lhs_dtype == dtype::kInt8 || lhs_dtype == dtype::kUInt8 || lhs_dtype == dtype::kInt16 ||
                         lhs_dtype == dtype::kUInt16 || lhs_dtype == dtype::kInt32 || lhs_dtype == dtype::kUInt32 ||
                         lhs_dtype == dtype::kInt64 || lhs_dtype == dtype::kUInt64;
    if (!numeric && !(op == "Equal" && lhs_dtype == dtype::kBool)) {
        return false;
    }
    const bool valid_output =
        out_dtype == dtype::kBool || (!node.Output(0).GetDeclaredType() && out_dtype == dtype::kUInt8);
    if (!valid_output) {
        return false;
    }

    std::array<::spacemit::core::SpineDims, 2> shapes;
    size_t                                     rank = 0;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto & input = node.Input(i);
        shapes[i]          = OnnxLogicalShape(input);
        if (shapes[i].empty() && input.GetDeclaredType() && !input.GetShape()) return false;
        rank = std::max(rank, shapes[i].size());
    }
    if (rank > ::common::DDim::kMaxRank) return false;

    ::spacemit::core::SpineDims output(rank, 1);
    for (size_t axis = 0; axis < rank; ++axis) {
        int64_t extent  = 1;
        bool    dynamic = false;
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
