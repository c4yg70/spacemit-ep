// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace cinn::hlir::framework {
namespace {

using cinn::common::Type;

std::vector<int64_t> GetValueShape(const ::pir::Value & value) {
    if (!value) {
        return {};
    }
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!tensor_type) {
        return {};
    }
    return ::common::vectorize<int64_t>(tensor_type.dims());
}

Type GetValueDtype(const ::pir::Value & value) {
    if (!value) {
        return cinn::common::Type{};
    }
    auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!type) {
        return cinn::common::Type{};
    }
    return pir::CompatibleInfo::ConvertIRType(type.dtype());
}

int64_t NumelBytes(const std::vector<int64_t> & shape, const Type & dtype) {
    int64_t numel = 1;
    for (int64_t d : shape) {
        numel *= d;
    }
    return numel * dtype.bytes();
}

// A scratch buffer's live interval in the group's op-index space.
struct Interval {
    int64_t birth;
    int64_t death;
    int64_t bytes;
};

// Per-op level bytes for the unified layout construction: A (constants, held
// whole), B (op-internal scratch — the caller decides whether the static
// budget or the solver's macro-step-inflated footprint). Level C is not a
// per-op quantity: it is the group's dataflow, priced by
// BuildGroupScratchIntervals from the value graph.
struct LevelBytes {
    int64_t constant{ 0 };
    int64_t temp{ 0 };
    SpmdWorkerPreparation preparation;
};

// The op's temp-buffer budget with the level-A calibration applied (§4.3):
// level A prices the kTcmPrepared tier EXACTLY — only a prepared (whole-staged)
// weight+bias set holds TCM, and the prepared flag is evaluated at the SAME
// capacity the lowering's prepare decision uses (`prepare_capacity` — the
// schedule budget), so the priced plan and the emitted plan are one plan. A
// non-prepared op stages NOTHING in group_prepare: its weight block is the
// loop-schedule solver's own footprint (dc_weight_tcm / mmt4d_weight_tcm /
// dw_weight_tmp), already priced per-buffer in level B. The old fallback priced
// that block a SECOND time in level A, so a mid-weight fp16 group was rejected
// on a double count (a 128-channel 3x3 priced 393792 against a 98304-byte
// physical layout) — conservative for the score, fatal for the whole f16
// chain, whose staged path is the only one this calibration touches (the RVV
// path reads the rhs straight from DDR and prices level A zero regardless).
SpmdTempBufferBudget CalibratedLevelBytes(const ::pir::Operation &          op,
                                          const OperationTilePlan &        plan,
                                          const std::vector<int64_t> &     output_tile_sizes,
                                          int64_t                          prepare_capacity) {
    auto *             iface   = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(op));
    SpmdTempBufferBudget budget = iface->GetBudget(output_tile_sizes, op);
    if (budget.constant_buffer_size > 0) {
        const auto prepare = DerivePreparePlan(op, plan, static_cast<std::size_t>(prepare_capacity));
        if (!prepare.prepared) {
            budget.constant_buffer_size = 0;
        } else {
            // Level A prices the prepared residency EXACTLY: the candidate set
            // the group_prepare segment materializes, in the buffers' resident
            // layout (a misaligned-OC bias staged padded). The raw GetBudget
            // sum omits the pad and counts pd_op.full-produced scalars the
            // prepare segment never copies — the priced plan and the emitted
            // plan must be one.
            int64_t staged = 0;
            for (const auto & candidate : prepare.candidates) {
                staged += candidate.resident_bytes;
            }
            budget.constant_buffer_size = staged;
        }
    }
    return budget;
}

// The unified scratch-layout intervals: preparation occupies [0, N-1],
// tile compute [N, 2*N-1]. Staged constants span both phases; computed
// residency spans its preparation through the last tile op. Prepare workspace
// is reusable by tile-local level B/C. Level C comes from the group's
// dataflow. ONE construction serves both the static analysis
// (AnalyzeTempBuffers) and the solver-aware evaluation
// (EvaluateUnifiedFootprint) — they differ only in the level-B bytes they
// feed in, so the alloc pass and the cluster score can never drift apart.
struct GroupScratchIntervals {
    std::vector<SpmdScratchInterval> intervals;
    int64_t                          intermediate_peak{ 0 };  // level-C lifetime peak
    std::vector<int64_t>             intermediate_live_by_op;
};

GroupScratchIntervals BuildGroupScratchIntervals(
    const std::vector<::pir::Operation *> &                                              ops,
    const std::unordered_map<const ::pir::Operation *, const OperationTilePlan *> &      plans_by_op,
    const std::vector<std::vector<int64_t>> &                                            op_tiles,
    const std::vector<LevelBytes> &                                                      levels,
    const std::unordered_map<::pir::Operation *, GroupHalo> *                            halos,
    const std::vector<std::vector<int64_t>> *                                            per_buffer_level_b = nullptr) {
    const int64_t         N = static_cast<int64_t>(ops.size());
    GroupScratchIntervals built;
    built.intermediate_live_by_op.resize(ops.size(), 0);

    // Level-C intervals from the group's dataflow. Level C prices exactly the
    // values the lowering materializes as scratch: produced in-group AND
    // consumed only in-group, live from the producer op to the last in-group
    // consumer. A group INPUT is read through the address proxy from DDR and a
    // group OUTPUT (any externally-consumed value, sole or additional consumer)
    // is written through it — neither occupies TCM, so neither is priced here;
    // an op's internal staging of a boundary input tile (e.g. the dwconv feature
    // gather) is that op's level B (the declarer's footprint), never level C.
    // This is the budget = physical-execution caliber: the alloc pass lays out
    // only the real intermediate temp_bufs, and a single-op group (no dataflow
    // edges at all) prices C = 0 — an atomic permute / GAP group used to carry
    // the identity budget's whole input+output tiles as fictional TCM and was
    // rejected as "does not fit" even though it allocates nothing.
    //
    // Each value's BYTES are its materialized shape: the producer's nominal
    // tile widened by its halo (the same capacity the group window plan supplies
    // to lowering; PIR result types keep their complete logical dimensions). The union of the
    // consumers' propagated windows used to miss the TRANSITIVE backward
    // widening — a stride-2 pool whose output feeds a 1x1 conv whose own output
    // a 3x3 conv halo-reads is widened through the chain, and under-pricing it
    // let the search fuse groups the physical layout later rejected.
    std::vector<Interval> c_intervals;
    int64_t               peak_C = 0;
    if (N >= 1) {
        std::unordered_map<::pir::Operation *, int64_t> op_index;
        op_index.reserve(ops.size());
        for (int64_t i = 0; i < N; ++i) {
            op_index[ops[i]] = i;
        }

        std::unordered_map<::pir::Value, int64_t>  producer_of;
        std::unordered_map<::pir::Value, int64_t>  value_bytes;
        std::unordered_map<::pir::Value, int64_t>  value_death;
        std::unordered_map<::pir::Value, bool>     value_external;
        for (int64_t i = 0; i < N; ++i) {
            for (const auto & r : ops[i]->results()) {
                producer_of[r] = i;
                // Materialized capacity is nominal ⊕ halo, independent of the
                // complete logical dimensions retained by the PIR value.
                std::vector<int64_t> shape = op_tiles[static_cast<std::size_t>(i)];
                if (halos != nullptr) {
                    const auto it = halos->find(ops[i]);
                    if (it != halos->end()) {
                        const auto & before = it->second.before;
                        const auto & after  = it->second.after;
                        for (std::size_t ax = 0; ax < shape.size() && ax < before.size() && ax < after.size(); ++ax) {
                            shape[ax] += before[ax] + after[ax];
                        }
                    }
                }
                value_bytes[r]    = NumelBytes(shape, GetValueDtype(r));
                value_death[r]    = -1;
                value_external[r] = false;
            }
        }

        for (int64_t i = 0; i < N; ++i) {
            auto * op = ops[i];
            if (op->num_results() == 0) {
                continue;
            }
            const auto operands = op->operands_source();
            for (size_t k = 0; k < operands.size(); ++k) {
                const ::pir::Value v = operands[k];
                if (producer_of.find(v) != producer_of.end()) {
                    // In-group edge: track the LAST consumer for the value's
                    // death (liveness end); the BYTES stay the materialized
                    // nominal⊕halo shape above. Boundary operands are skipped —
                    // the proxy reads them from DDR.
                    value_death[v] = std::max(value_death[v], i);
                }
            }
            for (const auto & r : op->results()) {
                for (auto u = r.use_begin(); u != r.use_end(); ++u) {
                    if (op_index.count(u->owner()) == 0) {
                        value_external[r] = true;
                        break;
                    }
                }
            }
        }

        for (const auto & [v, p] : producer_of) {
            if (value_external[v]) {
                continue;  // boundary value: proxy-written, never in TCM
            }
            if (value_death[v] >= 0) {
                c_intervals.push_back({ p, value_death[v], value_bytes[v] });  // intra-group edge
            }
        }
        // The producer_of walk above iterates a pointer-keyed unordered_map, so
        // the interval ORDER varies per process — and the first-fit simulation
        // below packs order-dependently, which used to flip `fits` (and with it
        // the fusion search's group formation) between runs. Sort to a
        // content-derived order: the layout stays optimal-in-approximation, the
        // decision becomes deterministic.
        std::sort(c_intervals.begin(), c_intervals.end(), [](const Interval & a, const Interval & b) {
            if (a.birth != b.birth) return a.birth < b.birth;
            if (a.death != b.death) return a.death < b.death;
            return a.bytes < b.bytes;
        });

        std::vector<int64_t> delta(N + 1, 0);
        for (const auto & itv : c_intervals) {
            delta[itv.birth] += itv.bytes;
            delta[itv.death + 1] -= itv.bytes;
        }
        int64_t cur = 0;
        for (int64_t t = 0; t < N; ++t) {
            cur += delta[t];
            built.intermediate_live_by_op[t] = cur;
            peak_C = std::max(peak_C, cur);
        }
    }

    int64_t A_total = 0;
    for (const LevelBytes & level : levels) {
        A_total += level.constant;
    }
    built.intervals.reserve(N + c_intervals.size() + 1);
    if (A_total > 0) {
        built.intervals.push_back({ "const_buffer", A_total, 0, 2 * N - 1 });
    }
    for (int64_t i = 0; i < N; ++i) {
        const auto & prep = levels[i].preparation;
        for (std::size_t b = 0; b < prep.resident_buffers.size(); ++b) {
            built.intervals.push_back({ "prepared_" + std::to_string(i) + "_" + std::to_string(b),
                                        prep.resident_buffers[b], i, 2 * N - 1 });
        }
        for (std::size_t b = 0; b < prep.workspace_buffers.size(); ++b) {
            built.intervals.push_back({ "prepare_tmp_" + std::to_string(i) + "_" + std::to_string(b),
                                        prep.workspace_buffers[b], i, i });
        }
        if (per_buffer_level_b != nullptr) {
            // ONE interval per declared scratch buffer, all at the op's own
            // position — the per-tensor structure the alloc pass lays out.
            for (std::size_t b = 0; b < (*per_buffer_level_b)[static_cast<std::size_t>(i)].size(); ++b) {
                const int64_t bytes = (*per_buffer_level_b)[static_cast<std::size_t>(i)][b];
                if (bytes > 0) {
                    built.intervals.push_back(
                        { "temp_b_" + std::to_string(i) + "_" + std::to_string(b), bytes, N + i, N + i });
                }
            }
        } else if (levels[i].temp > 0) {
            built.intervals.push_back({ "temp_b_" + std::to_string(i), levels[i].temp, N + i, N + i });
        }
    }
    for (size_t k = 0; k < c_intervals.size(); ++k) {
        built.intervals.push_back({ "data_" + std::to_string(k), c_intervals[k].bytes, N + c_intervals[k].birth,
                                    N + c_intervals[k].death });
    }
    built.intermediate_peak = peak_C;
    return built;
}

}  // namespace

SpmdTempBufferBudget SpmdTempBufferCalibrationCache::Get(const ::pir::Operation & op, const OperationTilePlan & plan,
                                                        const std::vector<int64_t> & nominal, int64_t capacity) {
    const Key key{ nominal, capacity };
    const auto found_op = budgets_.find(&op);
    if (found_op != budgets_.end()) {
        const auto found = found_op->second.find(key);
        if (found != found_op->second.end()) return found->second;
    }
    // Failed calibration must never leave a default or partial cache entry.
    const auto budget = CalibratedLevelBytes(op, plan, nominal, capacity);
    budgets_[&op].emplace(key, budget);
    return budget;
}

SpmdTempBufferAnalysisResult AnalyzeTempBuffers(const std::vector<::pir::Operation *> & ops,
                                                uint32_t                                num_threads,
                                                int64_t                                 tcm_buffer_size) {
    std::vector<OperationTilePlan> plans;
    plans.reserve(ops.size());
    for (const auto * op : ops) {
        if (op->num_results() != 0) {
            plans.push_back(BuildOperationTilePlan(*op, num_threads, common::DefaultDeviceTarget()));
        }
    }
    return AnalyzeTempBuffers(ops, plans, tcm_buffer_size);
}

SpmdTempBufferAnalysisResult AnalyzeTempBuffers(const std::vector<::pir::Operation *> & ops,
                                                const std::vector<OperationTilePlan> &  plans,
                                                int64_t                                 tcm_buffer_size,
                                                const std::unordered_map<::pir::Operation *, GroupHalo> * halos,
                                                SpmdTempBufferCalibrationCache * calibration_cache) {
    const int64_t                N = static_cast<int64_t>(ops.size());
    SpmdTempBufferAnalysisResult result;

    std::size_t expected_plan_count = 0;
    for (const auto * op : ops) {
        if (op->num_results() != 0) {
            ++expected_plan_count;
        }
    }
    PADDLE_ENFORCE_EQ(plans.size(), expected_plan_count,
                      ::common::errors::InvalidArgument("temp analysis plan count does not match operations"));

    std::unordered_map<const ::pir::Operation *, const OperationTilePlan *> plans_by_op;
    plans_by_op.reserve(plans.size());
    for (const auto & plan : plans) {
        PADDLE_ENFORCE_NOT_NULL(plan.source_op,
                                ::common::errors::InvalidArgument("temp analysis received a plan without source op"));
        // result(0) is the plan's representative output (multi-output atomic ops
        // like pd_op.split are planned at grid 1 and never tiled), so the shape
        // check below uses result(0) for every op.
        std::vector<int64_t> source_shape = GetValueShape(plan.source_op->result(0));
        if (source_shape.empty()) {
            source_shape.push_back(1);
        }
        PADDLE_ENFORCE_EQ(
            source_shape, plan.output_shape,
            ::common::errors::InvalidArgument("temp analysis plan output shape does not match operation"));
        BuildNominalTileShape(plan);
        const bool inserted = plans_by_op.emplace(plan.source_op, &plan).second;
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("temp analysis received duplicate operation plans"));
    }

    std::vector<std::vector<int64_t>> op_tiles(N);
    std::vector<SpmdTempBufferBudget> budgets(N);
    result.output_tile_sizes.resize(N);
    result.output_tile_counts.resize(N);
    int64_t A_total = 0;
    int64_t B_total = 0;
    for (int64_t i = 0; i < N; ++i) {
        auto * op = ops[i];
        if (op->num_results() == 0) {
            budgets[i]                   = SpmdTempBufferBudget{};
            op_tiles[i]                  = { 1 };
            result.output_tile_sizes[i]  = op_tiles[i];
            result.output_tile_counts[i] = 1;
            continue;
        }
        const auto plan_it = plans_by_op.find(op);
        PADDLE_ENFORCE_NE(
            plan_it, plans_by_op.end(),
            ::common::errors::InvalidArgument("temp analysis is missing a plan for operation {}", op->name()));
        PADDLE_ENFORCE_EQ(plan_it->second->source_op, op,
                          ::common::errors::InvalidArgument("temp analysis plan source does not match operation"));
        op_tiles[i]                  = BuildNominalTileShape(*plan_it->second);
        result.output_tile_sizes[i]  = op_tiles[i];
        result.output_tile_counts[i] = plan_it->second->tile_count;
        // The static analysis BOOTSTRAPS the schedule budget derivation: its
        // level A evaluates the prepared rule at the full TCM capacity (the
        // budget it feeds is not known yet). EvaluateUnifiedFootprint then
        // re-evaluates level A at that derived budget — the capacity the
        // dispatch and the lowering's prepare decision share — so the fits
        // gate prices the plan that is actually emitted.
        budgets[i] = calibration_cache != nullptr ?
                         calibration_cache->Get(*op, *plan_it->second, op_tiles[i], tcm_buffer_size) :
                         CalibratedLevelBytes(*op, *plan_it->second, op_tiles[i], tcm_buffer_size);
        A_total += budgets[i].constant_buffer_size;
        B_total += budgets[i].temp_buffer_size;
    }

    // Unified first-fit over ALL levels, one construction shared with the
    // solver-aware evaluation (EvaluateUnifiedFootprint): level A as one
    // [0, N-1] interval, level B per op at [i, i] with the static bytes here,
    // level C from the dataflow.
    std::vector<LevelBytes> levels(N);
    for (int64_t i = 0; i < N; ++i) {
        levels[i] = { budgets[i].constant_buffer_size, budgets[i].temp_buffer_size };
        if (ops[i]->num_results() != 0) {
            levels[i].preparation = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(*ops[i]))
                ->GetWorkerPreparation(*plans_by_op.at(ops[i]), *ops[i]);
        }
    }
    const GroupScratchIntervals built = BuildGroupScratchIntervals(ops, plans_by_op, op_tiles, levels, halos);
    const SpmdAllocationPlan   plan   = SimulateSpmdAllocation(built.intervals);

    result.constant_total     = A_total;
    result.temp_total         = B_total;
    result.intermediate_peak  = built.intermediate_peak;
    result.intermediate_live_by_op = built.intermediate_live_by_op;
    result.total              = plan.peak_bytes;
    result.fits               = result.total < tcm_buffer_size;
    result.schedule_available = std::max<int64_t>(0, tcm_buffer_size - result.total);
    return result;
}

int64_t EvaluateUnifiedFootprint(const std::vector<::pir::Operation *> &                   ops,
                                 const std::vector<OperationTilePlan> &                    plans,
                                 const std::vector<std::vector<int64_t>> &                 temp_bytes_by_plan,
                                 int64_t                                                   tcm_buffer_size,
                                 const std::unordered_map<::pir::Operation *, GroupHalo> * halos,
                                 int64_t                                                   prepare_capacity,
                                 const std::vector<int64_t> *                              prepared_bytes_by_plan) {
    if (prepare_capacity < 0) {
        prepare_capacity = tcm_buffer_size;
    }
    PADDLE_ENFORCE_EQ(temp_bytes_by_plan.size(), plans.size(),
                      ::common::errors::InvalidArgument(
                          "unified footprint needs one per-buffer level-B byte list per plan (got {} for {} plans)",
                          temp_bytes_by_plan.size(), plans.size()));
    if (prepared_bytes_by_plan != nullptr) {
        PADDLE_ENFORCE_EQ(
            prepared_bytes_by_plan->size(), plans.size(),
            ::common::errors::InvalidArgument("unified footprint needs one prepared byte count per plan"));
        for (int64_t bytes : *prepared_bytes_by_plan) {
            PADDLE_ENFORCE_GE(
                bytes, 0, ::common::errors::InvalidArgument("unified footprint prepared bytes must be nonnegative"));
        }
    }
    std::unordered_map<const ::pir::Operation *, const OperationTilePlan *> plans_by_op;
    plans_by_op.reserve(plans.size());
    for (const auto & plan : plans) {
        PADDLE_ENFORCE_EQ(
            plans_by_op.emplace(plan.source_op, &plan).second, true,
            ::common::errors::InvalidArgument("unified footprint requires unique plan source operations"));
    }
    const int64_t                    N = static_cast<int64_t>(ops.size());
    std::vector<std::vector<int64_t>> op_tiles(N);
    std::vector<LevelBytes>          levels(N);
    std::vector<std::vector<int64_t>> per_buffer(N);
    for (int64_t i = 0; i < N; ++i) {
        auto * op = ops[i];
        if (op->num_results() == 0) {
            op_tiles[i] = { 1 };
            per_buffer[static_cast<std::size_t>(i)] = {};
            continue;
        }
        const auto plan_it = plans_by_op.find(op);
        PADDLE_ENFORCE_NE(plan_it, plans_by_op.end(),
                          ::common::errors::InvalidArgument("unified footprint is missing a plan for operation {}",
                                                            op->name()));
        // Byte arrays are indexed by plans, independently of program-order ops.
        const auto plan_pos = static_cast<std::size_t>(plan_it->second - plans.data());
        op_tiles[i]        = BuildNominalTileShape(*plan_it->second);
        levels[i].constant =
            prepared_bytes_by_plan != nullptr ?
                (*prepared_bytes_by_plan)[plan_pos] :
                CalibratedLevelBytes(*op, *plan_it->second, op_tiles[i], prepare_capacity).constant_buffer_size;
        levels[i].preparation = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(*op))
            ->GetWorkerPreparation(*plan_it->second, *op);
        per_buffer[static_cast<std::size_t>(i)] = temp_bytes_by_plan[plan_pos];
    }
    const GroupScratchIntervals built = BuildGroupScratchIntervals(ops, plans_by_op, op_tiles, levels, halos, &per_buffer);
    return SimulateSpmdAllocation(built.intervals).peak_bytes;
}

}  // namespace cinn::hlir::framework
