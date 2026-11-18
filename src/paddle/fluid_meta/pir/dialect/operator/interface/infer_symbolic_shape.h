// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Symbolic shape inference bridge: RunInferSymbolicShape computes an op's
// output symbol::DimExpr shape from its input DimExpr shapes + attributes, and
// writes the result back via InferSymbolicShapeContext.

#pragma once

#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace paddle {
namespace dialect {

/// Recompute the symbolic output shape of `op` and record it in `ctx`.
/// Returns true if the op is supported.
bool RunInferSymbolicShape(::pir::Operation * op, ::pir::InferSymbolicShapeContext * ctx);

}  // namespace dialect
}  // namespace paddle
