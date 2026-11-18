// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../operator/utils/shape_analysis_utils.cc.

#include "paddle/fluid_meta/pir/dialect/operator/utils/shape_analysis_utils.h"

namespace paddle {
namespace dialect {

const symbol::ShapeOrDataDimExprs & GetOutputShape(const pir::InferSymbolicShapeContext * infer_context,
                                                   pir::Operation *                       op,
                                                   int                                    index) {
    return infer_context->GetShapeOrDataForValue(op->result(index));
}

}  // namespace dialect
}  // namespace paddle
