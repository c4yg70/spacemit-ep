// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/ir/ir.h"
#include "paddle/pir/include/core/program.h"

namespace cinn::hlir::framework {

// All coordinates and sizes are in the value's own logical element space.
struct AxisInterval {
    ir::Expr begin;
    ir::Expr size;
};

struct TensorRegion {
    std::vector<AxisInterval> axes;
    // A true flag makes the complete region empty regardless of axis fields;
    // those fields need not be zero when the flag is symbolic. Consumers must
    // use RegionIsEmpty, which also checks empty axes. This flag represents an
    // empty rank-zero request without confusing it with the scalar singleton.
    ir::Expr empty{ false };
};

// Constant folding for tile geometry, including Min/Max, checked signed
// arithmetic and exact int64 comparisons. Does not mutate its input expression.
ir::Expr SimplifyTileExpr(const ir::Expr & expression);

ir::Expr IntervalEnd(const AxisInterval & interval);
ir::Expr RegionIsEmpty(const TensorRegion & region);
AxisInterval IntersectIntervals(const AxisInterval & a, const AxisInterval & b);
AxisInterval CoverIntervals(const AxisInterval & a, const AxisInterval & b);
TensorRegion IntersectRegions(const TensorRegion & a, const TensorRegion & b);
TensorRegion CoverRegions(const TensorRegion & a, const TensorRegion & b);
TensorRegion LogicalDomain(const std::vector<int64_t> & full_shape);

enum class AxisAccessKind { kMapped, kBroadcast, kFull };

struct AxisAccess {
    AxisAccessKind kind{ AxisAccessKind::kMapped };
    int64_t output_axis{ 0 };
    int64_t scale{ 1 };
    int64_t shift{ 0 };
    int64_t tap_count{ 1 };
    int64_t tap_stride{ 1 };
};

struct OperandAccess {
    uint32_t access_id{ 0 };
    uint32_t operand_index{ 0 };
    uint32_t output_index{ 0 };
    std::vector<AxisAccess> input_axes;
};

struct OpTileAccess {
    std::vector<OperandAccess> tensor_reads;
    // A legacy description is deliberately not an implicit identity mapping.
    bool legacy{ false };
    std::string legacy_reason;
};

TensorRegion RequiredInputRegion(const OperandAccess & access, const TensorRegion & output,
                                const std::vector<int64_t> & input_full_shape);
// Both tap/full coordinate vectors are input-axis aligned, never compacted.
std::vector<ir::Expr> MapInputPoint(const OperandAccess & access, const std::vector<ir::Expr> & output_point,
                                 const std::vector<ir::Expr> & tap_indices,
                                 const std::vector<ir::Expr> & full_axis_indices);

// A transient projection from current PIR tensor types into planner inputs.
using LogicalShapeTable = std::unordered_map<::pir::Value, std::vector<int64_t>>;

void VerifyLogicalShapes(const ::pir::Program & program);
// Unused external bindings remain model boundaries but need no compute domain.
LogicalShapeTable ReadLogicalShapes(const ::pir::Program & program);
// Dense tensor types retain complete logical dimensions before and after grouping.
// Tile allocation capacity belongs to GroupWindowPlan, never the PIR type.
std::vector<int64_t> ReadLogicalShape(::pir::Value value);

}  // namespace cinn::hlir::framework
