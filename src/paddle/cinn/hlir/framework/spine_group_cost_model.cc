// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_group_cost_model.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {

spe::LoopScheduleCostModel GroupTileScheduleCostModel(const TargetCapabilities & caps,
                                                      double                     compute_flops_per_sec,
                                                      int64_t                    tile_count,
                                                      int64_t                    tiles_per_worker) {
    PADDLE_ENFORCE_EQ(tile_count > 0 && tiles_per_worker > 0 && tiles_per_worker <= tile_count, true,
                      ::common::errors::InvalidArgument("schedule cost requires positive tile counts"));
    for (const double rate :
         { caps.ddr_bandwidth_bytes_per_sec, caps.tcm_bandwidth_bytes_per_sec, compute_flops_per_sec }) {
        PADDLE_ENFORCE_EQ(std::isfinite(rate) && rate > 0, true,
                          ::common::errors::InvalidArgument("schedule cost requires positive finite rates"));
    }
    // DDR is shared across the SoC. TCM/compute run independently per core.
    // Normalize T*DDR + Q*(TCM+compute) by Q, including underfilled grids.
    const double ddr_concurrency = static_cast<double>(tile_count) / tiles_per_worker;
    return { caps.group_cost_ddr_weight * ddr_concurrency / caps.ddr_bandwidth_bytes_per_sec,
             caps.group_cost_tcm_weight / caps.tcm_bandwidth_bytes_per_sec,
             caps.group_cost_tcm_weight / caps.tcm_bandwidth_bytes_per_sec,
             caps.group_cost_compute_weight / compute_flops_per_sec };
}

GroupCost EvaluateGroupCost(const GroupCostFacts & facts, const TargetCapabilities & caps) {
    PADDLE_ENFORCE_GT(facts.active_workers, 0U,
                      ::common::errors::InvalidArgument("group cost requires active workers"));
    PADDLE_ENFORCE_GT(caps.ddr_bandwidth_bytes_per_sec, 0.0,
                      ::common::errors::InvalidArgument("DDR bandwidth must be positive"));
    PADDLE_ENFORCE_GT(caps.tcm_bandwidth_bytes_per_sec, 0.0,
                      ::common::errors::InvalidArgument("TCM bandwidth must be positive"));
    PADDLE_ENFORCE_GT(caps.per_core_flops_per_sec, 0.0,
                      ::common::errors::InvalidArgument("compute throughput must be positive"));
    GroupCost cost;
    const int64_t tiles_per_worker = std::max<int64_t>(1, facts.tiles_per_worker);
    // DDR facts are system-total traffic across all workers; the capability is
    // the SoC bandwidth. Dividing bandwidth by worker count multiplied every
    // partitioned activation/output by the worker count a second time.
    cost.ddr_time                  = (facts.ddr_read_bytes + facts.ddr_write_bytes) / caps.ddr_bandwidth_bytes_per_sec;
    // The scratch and halo terms are priced PER TILE above; a worker pays them
    // once per tile it processes, so scale to the slowest worker's tile count
    // (the wall-clock caliber, matching the imbalance term's per-worker view).
    const int64_t setup_tcm_bytes  = facts.setup_tcm_read_bytes + facts.setup_tcm_write_bytes;
    const int64_t tile_tcm_bytes =
        facts.tile_tcm_read_bytes + facts.tile_tcm_write_bytes + facts.tile_operation_cost_bytes;
    cost.tcm_time       = (setup_tcm_bytes + tile_tcm_bytes * tiles_per_worker) / caps.tcm_bandwidth_bytes_per_sec;
    cost.compute_time =
        (facts.setup_compute_ops + facts.tile_compute_ops * tiles_per_worker) / caps.per_core_flops_per_sec +
        facts.tile_compute_seconds * tiles_per_worker;
    // Imbalance carries a TIME dimension ((max - min) worker work idled per
    // step, converted at the compute rate), so it can be summed with the
    // traffic terms. A dimensionless [0, 1] ratio used to dominate total by 4-5
    // orders of magnitude (seconds are ~1e-6..1e-4) and made k decisions run on
    // noise — and k*nt structurally drives the ratio to 0, biasing every group
    // toward large k.
    // tile_compute_ops already scales by the slowest worker's tile count above.
    // Charging a separate max/min delta would count tail idle time twice.
    cost.imbalance = 0.0;
    // Halo materialization is already present in DDR windows and Level-C
    // traffic. A separate term would charge the same bytes twice.
    cost.halo_time      = 0.0;
    cost.budget_penalty = facts.fits ? 0.0 : std::numeric_limits<double>::infinity();
    cost.total = caps.group_cost_ddr_weight * cost.ddr_time + caps.group_cost_tcm_weight * cost.tcm_time +
                 caps.group_cost_compute_weight * cost.compute_time +
                 caps.group_cost_imbalance_weight * cost.imbalance + caps.group_cost_halo_weight * cost.halo_time +
                 cost.budget_penalty;
    return cost;
}

}  // namespace cinn::hlir::framework
