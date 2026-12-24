// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>

#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"

namespace pir {
class InferSymbolicShapeContext;
}

namespace paddle::dialect {

// Build can see materialized attributes or a single vector result where the
// inference pass sees tensor operands or separate results. Select it explicitly.
enum class BuildPolicy {
    kGeneric,    // Keep the generic builder's type and result assembly.
    kMetaFirst,  // Use all inferred types when available.
    kViewMeta,   // Recover view parameters before attempting single-result inference.
};

using InferMetaFn = decltype(InferMetaForOp);
using InferSymbolicFn = bool(::pir::Operation *, ::pir::InferSymbolicShapeContext *, const std::string &);

struct OpInferRule {
    InferMetaFn *     meta;
    InferSymbolicFn * symbolic;
    BuildPolicy       build_policy;
};

// A null entry means an unknown name. A declared rule can omit either
// callback without changing the unsupported result of that inference API.
const OpInferRule * FindOpInferRule(std::string_view name);

}  // namespace paddle::dialect
