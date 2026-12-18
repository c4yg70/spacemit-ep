// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_group_halo.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::hlir::framework {

/// Result of the group-level temp-buffer locality analysis.
///
/// `total` is the per-thread temp-buffer demand and is compared against the
/// per-thread TCM capacity (`Target::tcm_buffer_size_bytes`, 384KB by default).
struct SpmdTempBufferAnalysisResult {
    int64_t                           constant_total{ 0 };     // Σ level A (held whole)
    int64_t                           temp_total{ 0 };         // Σ static level B (diagnostic sum, lifetime-reused)
    int64_t                           intermediate_peak{ 0 };  // peak live level C (lifetime-reused)
    // Live level-C bytes at each compute operation in program-order `ops`.
    // Uses the same inclusive producer/last-consumer intervals as the unified
    // allocator, including materialized halos and persistent branches.
    std::vector<int64_t>               intermediate_live_by_op;
    int64_t                           total{ 0 };              // simulated peak, including computed preparation
    bool                              fits{ false };           // total < tcm_buffer_size
    // Headroom left after preparation and A/B/C demand is laid out. This is the budget a
    // diagnostic after the static layout, not the frozen Level-B solver budget.
    // Stage 6 derives operation-local headroom from intermediate_live_by_op
    // and reserves all prepared residents, retaining a uniform peak-C alternative.
    int64_t                           schedule_available{ 0 };  // = max(0, tcm_buffer_size - total)
    // Nominal output tiles consumed for each input operation, retained for
    // diagnostics and plan/analysis consistency checks.
    std::vector<std::vector<int64_t>> output_tile_sizes;
    std::vector<int64_t>              output_tile_counts;
};

/// Successful calibrated A/B queries for one unchanged search graph, target,
/// registry and logical-shape/provenance context. Never reuse after PIR mutation
/// or operation destruction. This does not cache plan validity, worker
/// preparation, group lifetimes or allocator results.
class SpmdTempBufferCalibrationCache {
  private:
    struct Entry {
        SpmdTempBufferBudget budget;
        std::vector<int64_t> constant_buffers;
    };
    using Key = std::pair<std::vector<int64_t>, int64_t>;
    std::unordered_map<const ::pir::Operation *, std::map<Key, Entry>> budgets_;

    Entry Get(const ::pir::Operation & op, const OperationTilePlan & plan,
              const std::vector<int64_t> & nominal, int64_t capacity);

    friend SpmdTempBufferAnalysisResult AnalyzeTempBuffers(
        const std::vector<::pir::Operation *> & ops, const std::vector<OperationTilePlan> & plans,
        int64_t tcm_buffer_size, const std::unordered_map<::pir::Operation *, GroupHalo> * halos,
        SpmdTempBufferCalibrationCache * calibration_cache);
};

/// Compute the per-thread temp-buffer demand of one group.
///
/// `ops` are in program (topological) order. Each op's output tile is derived
/// internally from its own output shape under the uniform `num_threads` spatial
/// partition; level A/B are held and summed, while level C (the intermediate
/// values flowing between in-group ops) is reused via lifetime analysis and
/// contributes only its peak.
/// This convenience overload has no program-level axis-role facts. Runtime
/// matrices require the overload accepting plans built with propagated roles.
SpmdTempBufferAnalysisResult AnalyzeTempBuffers(const std::vector<::pir::Operation *> & ops,
                                                uint32_t                                num_threads,
                                                int64_t                                 tcm_buffer_size);

/// Analyze a group using the already-built per-operation plans. This is the
/// authoritative entry point for callers that have completed tile planning.
/// `halos` (optional) carries the group's halo analysis: level C prices each
/// in-group value at its MATERIALIZED shape — the producer's nominal tile
/// widened by its halo (the same capacity the group window plan supplies to
/// lowering) — so the budget cannot under-price a value the lowering widens
/// (a stride-2 pool feeding a 1x1 conv whose own output a 3x3 conv halo-reads
/// is widened transitively, and the union-of-consumer-windows model missed
/// exactly that backward propagation). A null map prices the core tiles.
/// `calibration_cache` optionally reuses successful per-op A/B calibration at
/// the complete nominal shape and exact capacity. All plan validation, worker
/// preparation and group allocation still run on every call, including hits.
SpmdTempBufferAnalysisResult AnalyzeTempBuffers(const std::vector<::pir::Operation *> & ops,
                                                const std::vector<OperationTilePlan> &  plans,
                                                int64_t                                 tcm_buffer_size,
                                                const std::unordered_map<::pir::Operation *, GroupHalo> * halos = nullptr,
                                                SpmdTempBufferCalibrationCache * calibration_cache = nullptr);

/// The group's unified (lifetime-reuse) scratch footprint with each op's
/// level-B bytes replaced by the loop-schedule solver's chosen footprint
/// (`temp_bytes_by_plan`, indexed like `plans`; each entry holds ONE byte count
/// PER DECLARED SCRATCH BUFFER — the macro-step-inflated scratch per buffer, or
/// the single static budget for ops whose facts are undeclarable). One interval
/// per buffer entry, all at the op's own [i, i]: that is exactly the per-tensor
/// interval structure the alloc pass's physical layout sees, so the two first-
/// fit simulations agree instead of the bundled view packing tighter than the
/// split reality (a bundled per-op interval fits inside one large free slot;
/// the same bytes as same-time per-tensor intervals cannot share it).
///
/// `prepare_capacity` is the capacity the level-A (kTcmPrepared) rule is
/// evaluated at. It is independent from the post-A/C loop `schedule_budget`:
/// the former selects the residency set, then the latter is derived as
/// `tcm - prepared_A - level_C`. The same prepare capacity is stamped for
/// lowering replay, so this footprint prices the emitted level-A set exactly.
/// Defaults to `tcm_buffer_size` for callers without an explicit residency
/// decision.
///
/// `prepared_bytes_by_plan`, when supplied, is the already resolved level-A
/// residency for this exact plan/capacity choice, indexed like `plans`. Each
/// nonnegative entry is zero for an unprepared op or the sum of its prepared
/// candidates' resident bytes. The caller owns this fact; the evaluator uses
/// it directly and does not re-query the budget or prepare policy. A null
/// pointer retains the capacity-based level-A resolution above. Both byte
/// arrays follow their corresponding plan when `plans` is reordered; `ops`
/// retains execution order. Each plan must have a unique source operation.
int64_t EvaluateUnifiedFootprint(const std::vector<::pir::Operation *> &                   ops,
                                 const std::vector<OperationTilePlan> &                    plans,
                                 const std::vector<std::vector<int64_t>> &                 temp_bytes_by_plan,
                                 int64_t                                                   tcm_buffer_size,
                                 const std::unordered_map<::pir::Operation *, GroupHalo> * halos            = nullptr,
                                 int64_t                                                   prepare_capacity = -1,
                                 const std::vector<int64_t> * prepared_bytes_by_plan                        = nullptr);

/// Multi-phase, per-tensor unified scratch footprint matching lowering's
/// SpmdAllocTempBuffersPass::WalkOps granularity:
/// - `op_phases_by_plan` carries each plan's rule-derived multi-phase scratch
///   intervals (`EvaluateScratchPhases`, or a 1-phase entry for undeclared ops),
///   so preamble-hoisted calls (e.g. 2D materialized pack/im2col) and compute
///   loops occupy their exact sequential epochs.
/// - `prepared_buffers_by_plan`, when supplied, carries each plan's per-tensor
///   Level-A prepared candidate resident bytes (one interval per prepared tensor
///   so 64B alignment and placement match lowering exactly).
int64_t EvaluateUnifiedFootprint(const std::vector<::pir::Operation *> &                   ops,
                                 const std::vector<OperationTilePlan> &                    plans,
                                 const std::vector<spe::ScheduledOpPhases> &               op_phases_by_plan,
                                 int64_t                                                   tcm_buffer_size,
                                 const std::unordered_map<::pir::Operation *, GroupHalo> * halos                    = nullptr,
                                 int64_t                                                   prepare_capacity         = -1,
                                 const std::vector<std::vector<int64_t>> *                 prepared_buffers_by_plan = nullptr);

}  // namespace cinn::hlir::framework
