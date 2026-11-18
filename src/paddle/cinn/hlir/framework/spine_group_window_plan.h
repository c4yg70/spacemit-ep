// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_group_halo.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"

namespace cinn::hlir::framework {

using WindowAxisRoleMap =
    std::unordered_map<const ::pir::Operation *, std::vector<::paddle::dialect::AxisRole>>;

struct WindowPlanOptions {
    const WindowAxisRoleMap * axis_roles{ nullptr };
    bool materialize_halo{ true };
};

enum class WindowPlanRejectReason {
    kConflictingMovingFrame,
    kConflictingOwnedDomain,
    kIncompatibleTileOwnership,
    kInsufficientDefinedRegion
};

// Only these explicit candidate-legality failures may be caught by search.
// Missing facts, malformed descriptors and arithmetic overflow remain fatal.
class WindowPlanRejection : public std::invalid_argument {
  public:
    WindowPlanRejection(WindowPlanRejectReason reason, const std::string & detail);
    WindowPlanRejectReason reason() const { return reason_; }
  private:
    WindowPlanRejectReason reason_;
};

struct BoundaryInputWindow {
    TensorRegion read_region;
    // Tile-zero compatibility projection for ExtractTensorOp attributes.
    // Storage remains the complete source logical domain.
    std::vector<int64_t> sizes;
    std::vector<int64_t> origin;
};

struct ValueWindowPlan {
    std::vector<int64_t> logical_shape;
    TensorRegion nominal_region;
    std::optional<TensorRegion> owned_region;
    TensorRegion required_region;
    TensorRegion materialized_region;
    TensorRegion defined_region;
    TensorRegion iteration_region;
    std::vector<int64_t> capacity_shape;
};

struct OperandWindowPlan {
    uint32_t access_id{ 0 };
    uint32_t operand_index{ 0 };
    uint32_t output_index{ 0 };
    TensorRegion requested_region;
    TensorRegion semantic_valid_region;
};

// Constant projections used by candidate scoring and PIR materialization.
// They are derived from the same moving frames as GroupWindowPlan; computing
// them does not build the symbolic regions needed only by lowering.
struct OperandWindowFootprint {
    uint32_t access_id{ 0 };
    uint32_t operand_index{ 0 };
    uint32_t output_index{ 0 };
    // Actual execution request, including materialized output halo.
    std::vector<int64_t> requested_shape;
    // Frozen nominal-output request used only by the existing unscheduled
    // operand-zero DDR surcharge. It is not a storage or coverage envelope.
    std::vector<int64_t> nominal_requested_shape;
};

struct BoundaryInputFootprint {
    std::vector<int64_t> sizes;
    std::vector<int64_t> origin;
};

struct GroupWindowFootprint {
    std::unordered_map<::pir::Value, std::vector<int64_t>> capacity_shapes;
    std::unordered_map<const ::pir::Operation *, std::vector<OperandWindowFootprint>> operands;
    std::unordered_map<::pir::Value, BoundaryInputFootprint> boundary_inputs;
    std::unordered_map<::pir::Operation *, GroupHalo> halos;
};

GroupWindowFootprint AnalyzeGroupWindowFootprint(
    const std::vector<::pir::Operation *> & topological_ops,
    const LogicalShapeTable & full_shapes,
    const std::unordered_map<const ::pir::Operation *, OperationTilePlan> & plans,
    const std::vector<::pir::Value> & escaping_outputs,
    const WindowPlanOptions & options = {});

// Analysis lifetime is limited to an unchanged group DAG. Regions use tile_id
// in the canonical escaping output's frozen grid, not a consumer-owned view.
struct GroupWindowPlan {
    std::unordered_map<::pir::Value, ValueWindowPlan> values;
    std::unordered_map<const ::pir::Operation *, std::vector<OperandWindowPlan>> operands;
    std::vector<::pir::Operation *> operations;
    std::unordered_map<::pir::Value, BoundaryInputWindow> boundary_inputs;
    ir::Var tile_id{ "spine_window_tile" };
    int64_t tile_count{ 0 };

    // Exhaustive finite-grid verification for migration comparisons. It also
    // checks one inactive tile, so halo cannot revive an empty output tile.
    // AnalyzeGroupWindows proves static frame/capacity/coverage constraints;
    // candidate search never calls this exhaustive diagnostic.
    void Verify() const;
    void Dump(std::ostream & out) const;
};

GroupWindowPlan AnalyzeGroupWindows(
    const std::vector<::pir::Operation *> & topological_ops,
    const LogicalShapeTable & full_shapes,
    const std::unordered_map<const ::pir::Operation *, OperationTilePlan> & plans,
    const std::vector<::pir::Value> & escaping_outputs,
    const WindowPlanOptions & options = {});

TensorRegion InstantiateTileRegion(const TensorRegion & region, const ir::Var & formal_tile_id,
                                   const ir::Expr & actual_tile_id);

// Compatibility projection only: no independent halo propagation is run.
std::unordered_map<::pir::Operation *, GroupHalo> ProjectLegacyHalos(const GroupWindowPlan & plan);

}  // namespace cinn::hlir::framework
