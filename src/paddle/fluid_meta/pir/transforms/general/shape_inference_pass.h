// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/pir/include/dialect/shape/utils/dim_expr.h"
#include "paddle/pir/include/pass/pass.h"

namespace pir {
class InferSymbolicShapeContext;

// Local to the three pre-structure walks. The caller must end reuse before
// replacing or releasing any payload, even if the argument type stays the same.
struct ShapeInputData {
    struct Entry {
        uint32_t index;
        Value arg;
        Type type;
        std::vector<symbol::DimExpr> data;
    };

    bool TryApply(const Block & block, InferSymbolicShapeContext & context, const TensorDataContext & constants) const;

    // A populated batch can legitimately have no small integer inputs.
    const Block * block = nullptr;
    const TensorDataContext * constants = nullptr;
    uint32_t arg_count = 0;
    std::vector<Entry> entries;
};

// Seed only small integer scalars and vectors. The early folder never receives
// a runtime scope, even when the surrounding executor has one open.
void SeedShapeData(const Block & block, InferSymbolicShapeContext & context, const TensorDataContext * constants,
                   const TensorDataContext::RuntimeDataScope * runtime = nullptr, ShapeInputData * inputs = nullptr);

std::unique_ptr<Pass> CreateShapeInferencePass(const TensorDataContext * tensor_data = nullptr,
                                              bool require_concrete = false,
                                              const TensorDataContext::RuntimeDataScope * runtime = nullptr,
                                              ShapeInputData * inputs = nullptr);
}  // namespace pir
