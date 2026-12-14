// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/pir/include/pass/pass.h"

namespace pir {
class InferSymbolicShapeContext;

// Seed only small integer scalars and vectors. The early folder never receives
// a runtime scope, even when the surrounding executor has one open.
void SeedShapeData(const Block & block, InferSymbolicShapeContext & context, const TensorDataContext * constants,
                   const TensorDataContext::RuntimeDataScope * runtime = nullptr);

std::unique_ptr<Pass> CreateShapeInferencePass(const TensorDataContext * tensor_data = nullptr,
                                              bool require_concrete = false,
                                              const TensorDataContext::RuntimeDataScope * runtime = nullptr);
}  // namespace pir
