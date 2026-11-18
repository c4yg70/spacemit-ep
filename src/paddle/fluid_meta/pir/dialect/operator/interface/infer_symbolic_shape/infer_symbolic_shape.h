// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Minimal fluid operator dialect InferSymbolicShapeInterface alias. The per-op
// symbolic-shape helpers were re-implemented as RunInferSymbolicShape; this
// header only re-exports the PIR core's InferSymbolicShapeInterface under the
// paddle::dialect name that the cinn lowering code references.

#pragma once

#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape/cinn_op_infer_sym.h"
#include "paddle/pir/include/dialect/shape/interface/infer_symbolic_shape/infer_symbolic_shape.h"

namespace paddle::dialect {

using InferSymbolicShapeInterface = pir::InferSymbolicShapeInterface;

}  // namespace paddle::dialect
