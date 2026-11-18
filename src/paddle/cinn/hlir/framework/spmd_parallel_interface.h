// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework {

/// A per-axis tile region `[start, start + size)` of a rank-R tensor.
///
/// `start` and `size` both have length `rank`. An axis whose `size` equals the
/// tensor's full extent is "untiled" (the tile covers the whole axis). This is
/// the single unit of work one SPMD thread produces/consumes for an op.
struct SpmdTile {
    std::vector<int64_t> start;
    std::vector<int64_t> size;

    bool empty() const { return size.empty(); }
};

/// Explicit logical access and fusion-eligibility interface keyed by op type.
/// GroupWindowPlan owns propagation and materialization. The static SpmdTile
/// adapter below exists only for the current budget/prepare interfaces.
class SpmdParallelInterface {
  public:
    virtual ~SpmdParallelInterface() = default;

    /// Explicit tensor access semantics, separate from fusion eligibility.
    /// Unmigrated families return an explicit legacy description; no identity
    /// fallback is inferred from their physical tile shapes.
    virtual OpTileAccess DescribeTileAccess(const ::pir::Operation & op, const LogicalShapeTable & shapes) const;

    /// Result-zero axes that every active output tile must own completely.
    /// These operation-local constraints do not change tensor coordinate roles
    /// or follow from full input reads (a full read may feed a partial output).
    virtual std::vector<int64_t> FullOutputAxes(const ::pir::Operation & op) const {
        (void)op;
        return {};
    }

    /// Static budget adapter for result zero's logical output interval. Uses
    /// DescribeTileAccess + RequiredInputRegion and covers multiple accesses
    /// per original operand slot. Attribute/absent slots return empty tiles.
    /// Scalars use the budget's synthetic unit axis only at this boundary.
    /// Additional result accesses require atomic full-output execution and
    /// use each result's own logical domain. No family may override this path.
    std::vector<SpmdTile> PropagateInputTiles(const SpmdTile & output_tile,
                                             const ::pir::Operation & op) const;

    /// Whether this op must occupy its own group (never merged with a neighbour).
    /// Transpose / reshape / flatten are atomic: they act as a sync
    /// boundary between groups so a downstream op reads its own tensor layout
    /// without reverse-mapping the producer's perm/reshape. An atomic group is
    /// untiled (single worker) — the op reads its full input and writes its full
    /// output, so extract/insert carry full shapes.
    virtual bool ForbidsGroupMerge() const { return false; }

    /// Singleton execution may retain full-window storage effects even when
    /// the operation can participate in a tiled multi-operation group.
    virtual bool RequiresAtomicExecutionWhenStandalone() const { return ForbidsGroupMerge(); }

    /// Whether operand 0 must be a materialized full-feature group boundary.
    /// This is independent of output tiling: an op may read the full feature
    /// for a global calculation while writing disjoint output tiles in parallel.
    virtual bool RequiresBoundaryFeatureInput(const ::pir::Operation & op) const {
        (void)op;
        return false;
    }

};

/// Look up the logical-access interface for an op (by CINN op name, i.e.
/// `CompatibleInfo::OpName`). An op WITHOUT a registered interface fails loud:
/// identity tile propagation is a semantics claim (the op is injective /
/// broadcast-safe), so it is only available through explicit registration.
SpmdParallelInterface * GetSpmdParallelInterface(const std::string & op_name);

/// Return the logical region union represented by two half-open tiles. The
/// result uses `min(start)` and `max(start + size)` per axis.
SpmdTile UnionSpmdTiles(const SpmdTile & existing, const SpmdTile & incoming);

/// Register an op-type-specific interface. `op_name` is a CINN op name such as
/// "conv2d", "pool2d", "reduce_sum".
void RegisterSpmdParallelInterface(const std::string & op_name, std::unique_ptr<SpmdParallelInterface> iface);

}  // namespace cinn::hlir::framework
