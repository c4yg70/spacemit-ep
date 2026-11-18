// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <vector>

#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/pass/pass.h"

namespace pir {

/// Common-subexpression elimination: two ops with identical name, operands,
/// attributes, and result types compute the same value, so every use of the
/// later one is re-pointed at the first one and the later op is erased. The
/// scan is block-local (each block, including nested region blocks, is
/// deduplicated independently). Specialization/epilogue-fusion passes
/// materialize one constant per site (e.g. a `pd_op.full` zero/limit bound for
/// every relu/relu6 conv), so this collapses them into single defs.
///
/// `protected_values` are results referenced from outside the IR (graph
/// inputs/initializers/outputs held by the caller): an op defining one is
/// never erased, so the external handles cannot dangle.
/// Pass attributes kGraphOutputsAttr/kGraphInputsAttr/kQuantizationInitializersAttr
/// are read at Run time when preceding passes can replace those bindings.
/// Materializations used as inplace residual storage cannot merge in either
/// direction, even if their pure expressions are identical.
std::unique_ptr<Pass> CreateCommonSubexpressionEliminationPass(
    std::vector<Value> protected_values = {});

}  // namespace pir
