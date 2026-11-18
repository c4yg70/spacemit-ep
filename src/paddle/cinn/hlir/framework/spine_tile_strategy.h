// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"

namespace cinn::hlir::framework {

// Canonical slicing priority over the SPLITTABLE axis roles; smaller = slice
// first. Batch is first in every policy because receptive fields never cross
// N: it is the only load-balancing split with zero halo and zero
// over-production. The cost search compares spatial-before-channel with
// channel-before-spatial. Reduce and singleton axes are never split.
constexpr int kBatchSlicingPriority   = 0;
constexpr int kSpatialSlicingPriority = 1;
constexpr int kChannelSlicingPriority = 2;
// Any non-splittable role sorts after every splittable axis so it never wins a
// slice; whether it may be sliced is decided by IsSplittable, not by this value.
constexpr int kUnsplittableSlicingPriority = 3;

enum class TileSlicingOrder : uint8_t {
    kSpatialFirst,
    kChannelFirst,
};

struct TileStrategyAxis {
    bool    tiled{ false };
    int64_t nominal_tile{ 1 };
};

struct TileStrategy {
    std::vector<TileStrategyAxis> axes;
    TileSlicingOrder              slicing_order{ TileSlicingOrder::kSpatialFirst };
    int64_t                       channel_alignment{ 1 };
    int64_t                       parallel_loop_size{ 1 };
    int64_t                       tile_count{ 1 };
    int64_t                       schedule_budget{ 0 };
    // Independent threshold used by the declarer/group_prepare residency rule.
    // It must not be the post-A/C schedule headroom: doing so subtracts prepared
    // constants once before asking whether those same constants fit.
    int64_t                       prepare_capacity{ 0 };
};

struct TileStrategySearchSpace {
    std::vector<int64_t>                    output_shape;
    std::vector<::paddle::dialect::AxisRole> axis_roles;
    // Optional output-coordinate constraints, independent of semantic roles.
    std::vector<int64_t>                    axis_alignments;
    uint32_t                                num_threads{ 1 };
    int64_t                                 max_parallel_loop_size{ 1 };
    int64_t                                 batch_alignment{ 1 };
    int64_t                                 spatial_alignment{ 1 };
    int64_t                                 channel_alignment{ 1 };
    // Operation-local complete-output ownership, without changing axis roles.
    std::vector<int64_t>                    full_output_axes;
};

/// Whether a role may be sliced into tiles (batch / spatial / channel only;
/// reduce and singleton axes are read whole).
bool IsSplittable(::paddle::dialect::AxisRole role);

/// Slicing priority among splittable roles (see the constants above); returns
/// kUnsplittableSlicingPriority for reduce/singleton so they sort last.
int AxisSlicingPriority(::paddle::dialect::AxisRole role,
                        TileSlicingOrder             order = TileSlicingOrder::kSpatialFirst);

int64_t AxisAlignment(::paddle::dialect::AxisRole role, const TileStrategySearchSpace & space);

/// The single tile strategy for one parallel-loop-size `k`. Search and planning
/// both call this (directly, or via EnumerateTileStrategies) so a k-tile plan is
/// built by exactly one code path — never `front()` of the enumeration.
TileStrategy SelectTileStrategy(const TileStrategySearchSpace & space,
                                int64_t                         parallel_loop_size,
                                TileSlicingOrder                order = TileSlicingOrder::kSpatialFirst);

/// The full k = 1 .. max_parallel_loop_size strategy family, for the fusion
/// search's parallel-loop-size sweep.
std::vector<TileStrategy> EnumerateTileStrategies(const TileStrategySearchSpace & space);

}  // namespace cinn::hlir::framework
