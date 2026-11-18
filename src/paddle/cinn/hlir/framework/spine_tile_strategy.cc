// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_tile_strategy.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>

#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {
namespace {

int64_t CeilDiv(int64_t a, int64_t b) { return a / b + (a % b != 0); }

void ValidateSearchSpace(const TileStrategySearchSpace & space) {
    PADDLE_ENFORCE_GT(space.output_shape.size(), 0UL,
                      ::common::errors::InvalidArgument("tile strategy requires a non-empty shape"));
    PADDLE_ENFORCE_EQ(space.output_shape.size(), space.axis_roles.size(),
                      ::common::errors::InvalidArgument("tile strategy role rank mismatch"));
    PADDLE_ENFORCE_EQ(space.axis_alignments.empty() || space.axis_alignments.size() == space.output_shape.size(), true,
                      ::common::errors::InvalidArgument("tile strategy alignment rank mismatch"));
    for (const auto alignment : space.axis_alignments) {
        PADDLE_ENFORCE_GT(alignment, 0, ::common::errors::InvalidArgument("axis alignment must be positive"));
    }
    std::vector<bool> full(space.output_shape.size(), false);
    for (const auto axis : space.full_output_axes) {
        PADDLE_ENFORCE_EQ(axis >= 0 && static_cast<size_t>(axis) < full.size(), true,
                          ::common::errors::InvalidArgument("full output axis is out of range"));
        PADDLE_ENFORCE_EQ(full[axis], false,
                          ::common::errors::InvalidArgument("duplicate full output axis"));
        full[axis] = true;
    }
    PADDLE_ENFORCE_GT(space.num_threads, 0U,
                      ::common::errors::InvalidArgument("tile strategy requires workers"));
    PADDLE_ENFORCE_GT(space.max_parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("max parallel loop size must be positive"));
    for (int64_t extent : space.output_shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("tile extent must be positive"));
    }
}

TileStrategy BuildMainStrategy(const TileStrategySearchSpace & space, int64_t k, TileSlicingOrder order_policy) {
    TileStrategy result;
    result.parallel_loop_size = k;
    result.slicing_order      = order_policy;
    result.channel_alignment  = std::max<int64_t>(1, space.channel_alignment);
    result.axes.resize(space.output_shape.size());
    for (std::size_t i = 0; i < space.output_shape.size(); ++i) {
        result.axes[i].nominal_tile = space.output_shape[i];
    }
    std::vector<std::size_t> order(space.output_shape.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return AxisSlicingPriority(space.axis_roles[a], order_policy) <
               AxisSlicingPriority(space.axis_roles[b], order_policy);
    });
    int64_t remaining = k * static_cast<int64_t>(space.num_threads);
    int64_t count     = 1;
    for (std::size_t axis : order) {
        const auto role = space.axis_roles[axis];
        if (std::find(space.full_output_axes.begin(), space.full_output_axes.end(), axis) !=
            space.full_output_axes.end()) continue;
        if (!IsSplittable(role) || space.output_shape[axis] <= 1) continue;
        if (remaining <= 1) continue;
        int64_t alignment = std::max<int64_t>(1, AxisAlignment(role, space));
        if (!space.axis_alignments.empty()) {
            const int64_t local = space.axis_alignments[axis];
            const int64_t divisor = std::gcd(alignment, local);
            PADDLE_ENFORCE_LE(alignment / divisor, std::numeric_limits<int64_t>::max() / local,
                              ::common::errors::InvalidArgument("axis alignment overflows int64"));
            alignment = alignment / divisor * local;
        }
        const int64_t units      = CeilDiv(space.output_shape[axis], alignment);
        const int64_t partitions = std::min(remaining, units);
        if (partitions <= 1) continue;
        int64_t nominal = CeilDiv(units, partitions) * alignment;
        nominal         = std::min(nominal, space.output_shape[axis]);
        const int64_t actual = CeilDiv(space.output_shape[axis], nominal);
        result.axes[axis]     = { actual > 1, nominal };
        count *= actual;
        remaining /= actual;
    }
    result.tile_count = count;
    return result;
}

}  // namespace

bool IsSplittable(::paddle::dialect::AxisRole role) {
    using Role = ::paddle::dialect::AxisRole;
    switch (role) {
        case Role::kBatch:
        case Role::kSpatial:
        case Role::kChannel:
            return true;
        default:
            return false;
    }
}

int AxisSlicingPriority(::paddle::dialect::AxisRole role, TileSlicingOrder order) {
    using Role = ::paddle::dialect::AxisRole;
    switch (role) {
        case Role::kBatch:
            return kBatchSlicingPriority;
        case Role::kSpatial:
            return order == TileSlicingOrder::kSpatialFirst ? kSpatialSlicingPriority : kChannelSlicingPriority;
        case Role::kChannel:
            return order == TileSlicingOrder::kSpatialFirst ? kChannelSlicingPriority : kSpatialSlicingPriority;
        default:
            return kUnsplittableSlicingPriority;
    }
}

int64_t AxisAlignment(::paddle::dialect::AxisRole role, const TileStrategySearchSpace & space) {
    using Role = ::paddle::dialect::AxisRole;
    switch (role) {
        case Role::kBatch:
            return space.batch_alignment;
        case Role::kSpatial:
            return space.spatial_alignment;
        case Role::kChannel:
            return space.channel_alignment;
        default:
            return 1;
    }
}

TileStrategy SelectTileStrategy(const TileStrategySearchSpace & space,
                                int64_t                         parallel_loop_size,
                                TileSlicingOrder                order) {
    ValidateSearchSpace(space);
    PADDLE_ENFORCE_GT(parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("parallel loop size must be positive"));
    PADDLE_ENFORCE_LE(parallel_loop_size, space.max_parallel_loop_size,
                      ::common::errors::InvalidArgument("parallel loop size {} exceeds the maximum {}",
                                                        parallel_loop_size, space.max_parallel_loop_size));
    return BuildMainStrategy(space, parallel_loop_size, order);
}

std::vector<TileStrategy> EnumerateTileStrategies(const TileStrategySearchSpace & space) {
    ValidateSearchSpace(space);
    std::vector<TileStrategy> result;
    result.reserve(static_cast<std::size_t>(space.max_parallel_loop_size) * 2U);
    for (int64_t k = 1; k <= space.max_parallel_loop_size; ++k) {
        for (const TileSlicingOrder order : { TileSlicingOrder::kSpatialFirst,
                                              TileSlicingOrder::kChannelFirst }) {
            TileStrategy strategy = BuildMainStrategy(space, k, order);
            const bool duplicate = std::any_of(result.begin(), result.end(), [&](const TileStrategy & previous) {
                if (previous.tile_count != strategy.tile_count || previous.axes.size() != strategy.axes.size()) {
                    return false;
                }
                for (std::size_t axis = 0; axis < strategy.axes.size(); ++axis) {
                    if (previous.axes[axis].tiled != strategy.axes[axis].tiled ||
                        previous.axes[axis].nominal_tile != strategy.axes[axis].nominal_tile) {
                        return false;
                    }
                }
                return true;
            });
            if (!duplicate) result.push_back(std::move(strategy));
        }
    }
    return result;
}

}  // namespace cinn::hlir::framework
