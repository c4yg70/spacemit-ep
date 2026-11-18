// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"

namespace cinn::hlir::framework {

struct GroupCostFacts {
    // System-total DDR traffic across every worker and tile. This includes both
    // tensor-boundary traversals and scheduled kernel accesses (weight staging
    // or a kernel reading packed rhs directly from DDR).
    int64_t  ddr_read_bytes{ 0 };
    int64_t  ddr_write_bytes{ 0 };
    // Per-worker traffic outside the tile loop (group_prepare). It is paid once
    // by the slowest worker, never multiplied by tiles_per_worker.
    int64_t  setup_tcm_read_bytes{ 0 };
    int64_t  setup_tcm_write_bytes{ 0 };
    // Per-tile TCM traffic derived from scheduled call accesses plus Level-C
    // producer/consumer edges. operation_cost_bytes is an explicit
    // byte-equivalent transform/call penalty, not physical traffic.
    int64_t  tile_tcm_read_bytes{ 0 };
    int64_t  tile_tcm_write_bytes{ 0 };
    int64_t  tile_operation_cost_bytes{ 0 };
    double   tile_compute_ops{ 0.0 };
    // Declared kernels are converted with their implementation's throughput
    // before summation. tile_compute_ops holds only the undeclared fallback.
    double   tile_compute_seconds{ 0.0 };
    double   setup_compute_ops{ 0.0 };
    uint32_t active_workers{ 1 };
    // The slowest worker's tile count (ceil(tile_count / workers)). The
    // per-tile TCM terms (scratch read/write, halo over-read) are multiplied by
    // this so they price the TOTAL per-worker traffic a tiling actually
    // performs, not just one tile's footprint. Over-tiled grids (many small
    // tiles) re-read their halo and re-stage their scratch more often, which the
    // unscaled per-tile terms hide.
    int64_t  tiles_per_worker{ 1 };
    bool     fits{ false };
};

struct GroupCost {
    double ddr_time{ 0.0 };
    double tcm_time{ 0.0 };
    double compute_time{ 0.0 };
    double imbalance{ 0.0 };
    double halo_time{ 0.0 };
    double budget_penalty{ 0.0 };
    double total{ 0.0 };
};

// Per-tile schedule objective, normalized by the slowest worker's tile count.
// Its schedule-dependent cost times tiles_per_worker equals the group cost.
spe::LoopScheduleCostModel GroupTileScheduleCostModel(const TargetCapabilities & caps,
                                                      double                     compute_flops_per_sec,
                                                      int64_t                    tile_count,
                                                      int64_t                    tiles_per_worker);

GroupCost EvaluateGroupCost(const GroupCostFacts & facts, const TargetCapabilities & caps);

}  // namespace cinn::hlir::framework
