// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/framework/spine_tile_strategy.h"
#include "paddle/cinn/ir/ir.h"

namespace pir {
class Operation;
}

namespace cinn {
namespace hlir {
namespace framework {

struct TileAxisPlan {
    std::size_t output_axis{ 0 };
    int64_t     full_extent{ 0 };
    int64_t     nominal_tile{ 0 };
    int64_t     tile_count{ 0 };
};

struct OperationTilePlan {
    const ::pir::Operation * source_op{ nullptr };
    std::vector<int64_t>     output_shape;
    std::vector<TileAxisPlan> tile_axes;
    TileSlicingOrder         slicing_order{ TileSlicingOrder::kSpatialFirst };
    int64_t                  channel_alignment{ 1 };
    int64_t                   tile_count{ 0 };
    uint32_t                  parallel_grid{ 1 };
    int64_t                   parallel_loop_size{ 1 };
    std::vector<int64_t>      halo_before;
    std::vector<int64_t>      halo_after;
};

// Freeze each member's nominal execution decision. Tensor types stay logical;
// allocation capacity and halo are derived by the group window analysis.
inline constexpr char kOperationTilePlanAttr[] = "spine.operation_tile_plan";
void WriteOperationTilePlan(::pir::Operation * op, const OperationTilePlan & plan);
OperationTilePlan ReadOperationTilePlan(const ::pir::Operation & op);

// The conv group count carried by an op (`group` attribute), 1 when the op has
// none. This is the ONE place the attribute is read: every consumer -- the tile
// plan, the temp-buffer budgets, the schedule analysis -- derives its per-group
// quantities from here rather than parsing the attribute again.
int64_t ReadOperationConvGroup(const ::pir::Operation & op);

// The per-group output channel extent `OC/group` of a grouped conv op, or 0
// when the op has no group partition (no `group` attribute, or group == 1).
//
// A grouped conv is `group` INDEPENDENT problems sharing one output tensor, and
// one kernel call must stay inside ONE group -- its activation window is that
// group's input channels and its rhs is that group's weight slice. The channel
// tile ALIGNMENT is therefore a multiple of this extent (see the cluster pass's
// group channel alignment), which makes every channel tile a whole number of
// groups; the group itself is a LOOP axis inside the tile, because the worker
// budget can be smaller than the group count. `roles` names the output channel
// axis (kChannel); a miss or an indivisible channel count fails loud, because
// either is a malformed op rather than something to tile around.
int64_t DeriveChannelGroupExtent(const ::pir::Operation &                         op,
                                 const std::vector<int64_t> &                     output_shape,
                                 const std::vector<::paddle::dialect::AxisRole> & roles);

// Logical output-coordinate alignment required by the selected kernel. Both
// strategy search and materialized planning consume this same constraint.
std::vector<int64_t> OperationAxisAlignments(const ::pir::Operation & op);

// Runtime matrices require axis_roles from program-level analysis; their
// logical free-axis roles cannot be inferred from an isolated operation.
OperationTilePlan BuildOperationTilePlan(const ::pir::Operation & op,
                                         uint32_t                 num_threads,
                                         const common::Target &   target,
                                         int64_t                  parallel_loop_size = 1,
                                         TileSlicingOrder         slicing_order = TileSlicingOrder::kSpatialFirst,
                                         int64_t                  channel_alignment = 0,
                                         const std::vector<::paddle::dialect::AxisRole> * axis_roles = nullptr);

/// Derive the nominal per-axis output tile shape shared by planning and
/// temp-buffer analysis. Untiled axes retain their full extent.
std::vector<int64_t> BuildNominalTileShape(const std::vector<int64_t> & output_shape, uint32_t parallel_grid);

/// Reconstruct the nominal shape recorded by an operation plan.
std::vector<int64_t> BuildNominalTileShape(const OperationTilePlan & plan);

std::vector<ir::Expr> BuildTileCoordinates(const OperationTilePlan & plan, const ir::Expr & tile_id);

// Coverage of the leading (batch) axis by one worker's consecutive tile IDs.
// max_extent sizes worker-local preparation; total_extent prices system traffic.
struct WorkerBatchRange {
    ir::Expr begin;
    ir::Expr end;
    int64_t max_extent{ 0 };
    int64_t total_extent{ 0 };
};
WorkerBatchRange BuildWorkerBatchRange(const OperationTilePlan & plan, const ir::Expr & worker);

std::vector<ir::Expr> BuildTileOrigins(const OperationTilePlan & plan, const std::vector<ir::Expr> & tile_coordinates);

std::vector<ir::Expr> BuildActualTileExtents(const OperationTilePlan &     plan,
                                             const std::vector<ir::Expr> & tile_origins);

}  // namespace framework
}  // namespace hlir
}  // namespace cinn
