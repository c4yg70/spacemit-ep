// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../infer_symbolic_shape/cinn_op_infer_sym.{h,cc}.
// Only the two manual cinn ops (Concat/Split) that the cinn manual_op.cc calls
// are kept; the constraint-building / data-carrying logic was dropped.

#pragma once

#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace cinn {
namespace dialect {

inline bool ConcatOpInferSymbolicShape(pir::Operation * op, pir::InferSymbolicShapeContext * infer_context) {
    const auto input_values = op->operands_source();
    if (input_values.empty()) {
        return false;
    }
    int       axis     = op->attributes().at("axis").dyn_cast<pir::Int32Attribute>().data();
    auto      out_dims = infer_context->GetShapeOrDataForValue(input_values[0]).shape();
    const int rank     = static_cast<int>(out_dims.size());
    if (axis < 0) {
        axis += rank;
    }
    for (size_t i = 1; i < input_values.size(); ++i) {
        const auto & operand = infer_context->GetShapeOrDataForValue(input_values[i]);
        out_dims[axis]       = out_dims[axis] + operand.shape()[axis];
    }
    infer_context->SetShapeOrDataForValue(op->result(0), symbol::TensorShapeOrDataDimExprs(out_dims));
    return true;
}

inline bool SplitOpInferSymbolicShape(pir::Operation * op, pir::InferSymbolicShapeContext * infer_context) {
    auto          in   = infer_context->GetShapeOrDataForValue(op->operand_source(0)).shape();
    int64_t       axis = static_cast<int64_t>(op->attribute("axis").dyn_cast<pir::Int32Attribute>().data());
    const int64_t rank = static_cast<int64_t>(in.size());
    if (axis < 0) {
        axis += rank;
    }
    const int64_t n = static_cast<int64_t>(op->num_results());
    if (n == 0) {
        return false;
    }
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        auto dims  = in;
        dims[axis] = dims[axis] / symbol::DimExpr(n);
        infer_context->SetShapeOrDataForValue(op->result(i), symbol::TensorShapeOrDataDimExprs(dims));
    }
    return true;
}

}  // namespace dialect
}  // namespace cinn
