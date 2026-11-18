// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework {

struct OperationTilePlan;

// Computed worker preparation is invocation-local, not initializer staging.
// Resident buffers survive every inner tile; workspace dies before tile compute.
struct SpmdWorkerPreparation {
    std::vector<int64_t> resident_buffers;
    std::vector<int64_t> workspace_buffers;
    int64_t ddr_read_bytes{ 0 };  // system total
    int64_t tcm_read_bytes{ 0 };  // busiest worker
    int64_t tcm_write_bytes{ 0 };
    double compute_ops{ 0.0 };
};

/// Per-op TCM temp-buffer demand under one output tiling.
///
/// Three levels, mirroring how a group's temp buffers are laid out in the
/// worker's shared scratch buffer (see SpmdAllocTempBuffersPass):
///   A. constant_buffer_size - weight prepack copied to temp_buffer. Vertical
///                             fusion keeps OC unsplit, so this is held whole.
///   B. temp_buffer_size     - op-internal lowering scratch (loop-local temps
///                             like temp_im2col/temp_pack/weight_tcm).
///   C. is NOT a per-op quantity: the group's dataflow intermediates (values
///                             produced and consumed in-group) are priced by
///                             BuildGroupScratchIntervals from the group's own
///                             dataflow, never summed from per-op budgets.
struct SpmdTempBufferBudget {
    int64_t constant_buffer_size{ 0 };
    int64_t temp_buffer_size{ 0 };
};

/// One level-A operand selected as a group_prepare candidate: the operand's
/// PIR index and its whole (untiled) byte size.
struct SpmdPrepareCandidate {
    std::size_t operand_index{ 0 };
    // Bytes the group_prepare copy moves from the source operand.
    int64_t     bytes{ 0 };
    // Bytes the prepared TCM buffer actually occupies. Differs from `bytes`
    // when the consumer reads the constant in a padded layout: a conv bias
    // with OC not nb-aligned is staged as [ceil(oc/nb)*nb] — the mmt4d
    // epilogue reads nb bias values per OC block regardless of the tail
    // clamp, so the buffer must be readable to the block ceiling. The pad is
    // built once per worker in group_prepare instead of once per tile.
    int64_t     resident_bytes{ 0 };
};

/// Per-op interface reporting the temp-buffer bytes an op needs to lower one
/// output tile. Keyed by op type (CINN op name), same registry pattern as
/// SpmdParallelInterface.
class SpmdTempBufferInterface {
  public:
    virtual ~SpmdTempBufferInterface() = default;

    /// @param output_tile_sizes Per-axis tile size of the op's (single) output;
    ///                          an axis whose size equals the full extent is untiled.
    /// @param op The PIR operation (reads input/output/weight/dtype shapes).
    virtual SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                           const ::pir::Operation &     op) const = 0;

    virtual SpmdWorkerPreparation GetWorkerPreparation(const OperationTilePlan &,
                                                       const ::pir::Operation &) const {
        return {};
    }

    /// The op's level-A operands read WHOLE (tile window == full shape) — the
    /// execution-side definition of the level-A set GetBudget prices. These are
    /// the group_prepare candidates: when the op's weight is whole-staged (the
    /// declarer's `weight_full_fits`), BucketLower stages every one of them once
    /// per worker. Default: no candidates (no constants to prepare). Exposing
    /// the query HERE keeps the budget-side and execution-side definitions of
    /// level A in one interface — they cannot drift apart.
    virtual std::vector<SpmdPrepareCandidate> GetPrepareCandidates(const std::vector<int64_t> & output_tile_sizes,
                                                                   const ::pir::Operation &     op) const {
        (void)output_tile_sizes;
        (void)op;
        return {};
    }
};

/// Look up the temp-buffer interface for an op (by CINN op name, i.e.
/// `CompatibleInfo::OpName`). An op WITHOUT a registered interface fails loud:
/// a silent zero budget would hide a real footprint from the capacity
/// analysis, so the zero-budget identity is only available through explicit
/// registration.
SpmdTempBufferInterface * GetSpmdTempBufferInterface(const std::string & op_name);

/// Register an op-type-specific interface. `op_name` is a CINN op name such as
/// "conv2d", "depthwise_conv2d".
void RegisterSpmdTempBufferInterface(const std::string & op_name, std::unique_ptr<SpmdTempBufferInterface> iface);

}  // namespace cinn::hlir::framework
