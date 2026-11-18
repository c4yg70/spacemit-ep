// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Axis-role resolution for the tile compiler. Consumes AxisRoleInterface's
// static signatures for the algorithm ops and resolves the generic pd_op view
// and elementwise ops from their operands.
//
// Before propagation, equal-shape binary joins can constrain graph-input
// fallback roles from a static result signature. Constraints cross
// shape-preserving unary/cast/copy chains and may follow a runtime MatMul's
// exact M/N free-axis relation back to external operands. Input constraints
// are per axis: K and input batch roles are not inferred from matrix outputs.
// All uses share the constraints; incompatible explicit constraints fail.
// Ordinary views and established producer signatures remain barriers.
//
// Roles flow in BOTH directions until nothing new appears. A view op is a
// constraint between its operands and its result, and which end states it is
// not known in advance: a reshape that merges attention heads back into
// features has no forward answer (its input axes read as batch and channel),
// while the residual add that consumes the merged value names it exactly. So
// the analysis iterates a forward sweep (signature ops state themselves, view
// and elementwise ops follow their operands) and a backward sweep (a resolved
// consumer names the operands the forward direction could not decide, for the
// relations that are exact inverses), writing only into still-unknown slots.
// An op that stays unresolved is reported with the reason the forward
// direction recorded for it.
//
// The result is a side table keyed by Operation*, so the analysis runs before
// group cluster reparents ops into parallel_dispatch regions (the Operation*
// stays stable across reparenting).

#pragma once

#include <unordered_map>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn {
namespace dialect {
namespace ir {

using AxisRoleMap =
    std::unordered_map<const ::pir::Operation *, std::vector<::paddle::dialect::AxisRole>>;

/// Run the forward axis-role propagation over the flat top-level op list and
/// return the per-op output-axis role table. Fails loud on any op without a
/// static signature or a recognized propagation rule.
AxisRoleMap RunAxisRoleAnalysis(::pir::Program * program);

}  // namespace ir
}  // namespace dialect
}  // namespace cinn
