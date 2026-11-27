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

// A scratch buffer's live interval in both op-index space (for per-op live-C
// diagnostics) and schedule-epoch space (for unified layout simulation).
struct Interval {
    int64_t birth_op;
    int64_t death_op;
    int64_t birth_epoch;
    int64_t death_epoch;
    int64_t bytes;
};

// Per-op level bytes for the unified layout construction: A (constants, held
// whole as per-tensor resident buffers), B (op-internal scratch — static budget
// here or multi-phase solver intervals in BuildGroupScratchIntervals). Level C
// is not a per-op quantity: it is the group's dataflow, priced by
// BuildGroupScratchIntervals from the value graph.
struct LevelBytes {
    int64_t               constant{ 0 };
    std::vector<int64_t>  constant_buffers;
    int64_t               temp{ 0 };
    SpmdWorkerPreparation preparation;
};

struct CalibratedBudget {
    SpmdTempBufferBudget budget;
    std::vector<int64_t> constant_buffers;
};

// The op's temp-buffer budget with the level-A calibration applied (§4.3):
// level A prices the kTcmPrepared tier EXACTLY — only a prepared (whole-staged)
// weight+bias set holds TCM, and the prepared flag is evaluated at the SAME
// capacity the lowering's prepare decision uses (`prepare_capacity` — the
// schedule budget), so the priced plan and the emitted plan are one plan. A
// non-prepared op stages NOTHING in group_prepare: its weight block is the
// loop-schedule solver's own footprint (dc_weight_tcm / mmt4d_weight_tcm /
// dw_weight_tmp), already priced per-buffer in level B. Per-candidate resident
// buffer sizes are retained so Search emits one interval per prepared tensor
// (matching lowering's 64B per-buffer alignment and placement).
CalibratedBudget CalibratedLevelBytes(const ::pir::Operation &     op,
                                      const OperationTilePlan &    plan,
                                      const std::vector<int64_t> & output_tile_sizes,
                                      int64_t                      prepare_capacity) {
    auto *           iface = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(op));
    CalibratedBudget calibrated;
    calibrated.budget = iface->GetBudget(output_tile_sizes, op);
    if (calibrated.budget.constant_buffer_size > 0) {
        const auto prepare = DerivePreparePlan(op, plan, static_cast<std::size_t>(prepare_capacity));
        if (!prepare.prepared) {
            calibrated.budget.constant_buffer_size = 0;
        } else {
            // Level A prices the prepared residency EXACTLY: the candidate set
            // the group_prepare segment materializes, in the buffers' resident
            // layout (a misaligned-OC bias staged padded).
            int64_t staged = 0;
            calibrated.constant_buffers.reserve(prepare.candidates.size());
            for (const auto & candidate : prepare.candidates) {
                if (candidate.resident_bytes > 0) {
                    calibrated.constant_buffers.push_back(candidate.resident_bytes);
                }
                staged += candidate.resident_bytes;
            }
            calibrated.budget.constant_buffer_size = staged;
        }
    }
    return calibrated;
}

// The unified scratch-layout intervals: preparation occupies [0, N-1],
// tile compute [N, last_epoch] where each op `i` occupies `phase_count[i]`
// consecutive epochs (`1` for static/single-phase ops, or `EvaluateScratchPhases`
// for scheduled multi-phase ops). Staged constants span [0, last_epoch] as one
// interval per prepared tensor; computed residency spans its preparation through
// `last_epoch`. Prepare workspace is reusable by tile-local level B/C. Level C
// comes from the group's dataflow. ONE construction serves both the static
// analysis (AnalyzeTempBuffers) and the solver-aware evaluation
// (EvaluateUnifiedFootprint), keeping search and lowering on one simulator,
// one per-tensor granularity, and one multi-phase epoch model.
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
    const std::vector<spe::ScheduledOpPhases> *                                          op_phases = nullptr) {
    (void) plans_by_op;
    const int64_t         N = static_cast<int64_t>(ops.size());
    GroupScratchIntervals built;
    built.intermediate_live_by_op.resize(ops.size(), 0);

    std::vector<int64_t> op_base(static_cast<std::size_t>(N + 1), N);
    for (int64_t i = 0; i < N; ++i) {
        const int64_t count = op_phases != nullptr ? (*op_phases)[static_cast<std::size_t>(i)].phase_count : 1;
        PADDLE_ENFORCE_GE(count, 1,
                          ::common::errors::InvalidArgument("scheduled op phase_count must be positive"));
        op_base[static_cast<std::size_t>(i + 1)] = op_base[static_cast<std::size_t>(i)] + count;
    }
    const int64_t last_epoch = N > 0 ? op_base[static_cast<std::size_t>(N)] - 1 : 0;

    // Level-C intervals from the group's dataflow. Level C prices exactly the
    // values the lowering materializes as scratch: produced in-group AND
    // consumed only in-group, live from the producer op's output phase to the
    // last in-group consumer's input phase.
    std::vector<Interval> c_intervals;
    int64_t               peak_C = 0;
    if (N >= 1) {
        std::unordered_map<::pir::Operation *, int64_t> op_index;
        op_index.reserve(ops.size());
        for (int64_t i = 0; i < N; ++i) {
            op_index[ops[i]] = i;
        }

        std::unordered_map<::pir::Value, int64_t> producer_of;
        std::unordered_map<::pir::Value, int64_t> value_bytes;
        std::unordered_map<::pir::Value, int64_t> value_death_op;
        std::unordered_map<::pir::Value, int64_t> value_death_epoch;
        std::unordered_map<::pir::Value, bool>    value_external;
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
                value_bytes[r]       = NumelBytes(shape, GetValueDtype(r));
                value_death_op[r]    = -1;
                value_death_epoch[r] = -1;
                value_external[r]    = false;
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
                    value_death_op[v] = std::max(value_death_op[v], i);
                    const int64_t use_phase =
                        op_phases != nullptr
                            ? (k == 0 ? (*op_phases)[static_cast<std::size_t>(i)].input_last_phase
                                      : (*op_phases)[static_cast<std::size_t>(i)].phase_count - 1)
                            : 0;
                    const int64_t use_epoch = op_base[static_cast<std::size_t>(i)] + use_phase;
                    value_death_epoch[v]    = std::max(value_death_epoch[v], use_epoch);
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
            if (value_death_op[v] >= 0) {
                const int64_t birth_phase =
                    op_phases != nullptr ? (*op_phases)[static_cast<std::size_t>(p)].output_first_phase : 0;
                const int64_t birth_epoch = op_base[static_cast<std::size_t>(p)] + birth_phase;
                c_intervals.push_back({ p, value_death_op[v], birth_epoch, value_death_epoch[v], value_bytes[v] });
            }
        }
        // Sort to a content-derived order so layout simulation is deterministic
        // regardless of pointer-keyed hash-map iteration order.
        std::sort(c_intervals.begin(), c_intervals.end(), [](const Interval & a, const Interval & b) {
            if (a.birth_epoch != b.birth_epoch) return a.birth_epoch < b.birth_epoch;
            if (a.death_epoch != b.death_epoch) return a.death_epoch < b.death_epoch;
            return a.bytes < b.bytes;
        });

        std::vector<int64_t> delta(N + 1, 0);
        for (const auto & itv : c_intervals) {
            delta[itv.birth_op] += itv.bytes;
            delta[itv.death_op + 1] -= itv.bytes;
        }
        int64_t cur = 0;
        for (int64_t t = 0; t < N; ++t) {
            cur += delta[t];
            built.intermediate_live_by_op[t] = cur;
            peak_C = std::max(peak_C, cur);
        }
    }

    built.intervals.reserve(static_cast<std::size_t>(N) + c_intervals.size() + 4);
    for (int64_t i = 0; i < N; ++i) {
        const auto & level = levels[static_cast<std::size_t>(i)];
        if (!level.constant_buffers.empty()) {
            for (std::size_t b = 0; b < level.constant_buffers.size(); ++b) {
                if (level.constant_buffers[b] > 0) {
                    built.intervals.push_back({ "const_" + std::to_string(i) + "_" + std::to_string(b),
                                                level.constant_buffers[b], 0, last_epoch });
                }
            }
        } else if (level.constant > 0) {
            built.intervals.push_back({ "const_" + std::to_string(i), level.constant, 0, last_epoch });
        }
    }
    for (int64_t i = 0; i < N; ++i) {
        const auto & prep = levels[static_cast<std::size_t>(i)].preparation;
        for (std::size_t b = 0; b < prep.resident_buffers.size(); ++b) {
            built.intervals.push_back({ "prepared_" + std::to_string(i) + "_" + std::to_string(b),
                                        prep.resident_buffers[b], i, last_epoch });
        }
        for (std::size_t b = 0; b < prep.workspace_buffers.size(); ++b) {
            built.intervals.push_back({ "prepare_tmp_" + std::to_string(i) + "_" + std::to_string(b),
                                        prep.workspace_buffers[b], i, i });
        }
        if (op_phases != nullptr) {
            const auto & phases = (*op_phases)[static_cast<std::size_t>(i)];
            const int64_t base  = op_base[static_cast<std::size_t>(i)];
            for (std::size_t b = 0; b < phases.buffers.size(); ++b) {
                const auto & buf = phases.buffers[b];
                if (buf.bytes > 0) {
                    built.intervals.push_back({ "temp_b_" + std::to_string(i) + "_" + std::to_string(b), buf.bytes,
                                                base + buf.birth_phase, base + buf.death_phase });
                }
            }
        } else if (levels[static_cast<std::size_t>(i)].temp > 0) {
            const int64_t base = op_base[static_cast<std::size_t>(i)];
            built.intervals.push_back(
                { "temp_b_" + std::to_string(i), levels[static_cast<std::size_t>(i)].temp, base, base });
        }
    }
    for (size_t k = 0; k < c_intervals.size(); ++k) {
        built.intervals.push_back(
            { "data_" + std::to_string(k), c_intervals[k].bytes, c_intervals[k].birth_epoch, c_intervals[k].death_epoch });
    }
    built.intermediate_peak = peak_C;
    return built;
}

}  // namespace

SpmdTempBufferCalibrationCache::Entry SpmdTempBufferCalibrationCache::Get(const ::pir::Operation &     op,
                                                                          const OperationTilePlan &    plan,
                                                                          const std::vector<int64_t> & nominal,
                                                                          int64_t                      capacity) {
    const Key  key{ nominal, capacity };
    const auto found_op = budgets_.find(&op);
    if (found_op != budgets_.end()) {
        const auto found = found_op->second.find(key);
        if (found != found_op->second.end()) return found->second;
    }
    // Failed calibration must never leave a default or partial cache entry.
    const auto  calibrated = CalibratedLevelBytes(op, plan, nominal, capacity);
    const Entry entry{ calibrated.budget, calibrated.constant_buffers };
    budgets_[&op].emplace(key, entry);
    return entry;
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
    std::vector<CalibratedBudget>     calibrated(N);
    result.output_tile_sizes.resize(N);
    result.output_tile_counts.resize(N);
    int64_t A_total = 0;
    int64_t B_total = 0;
    for (int64_t i = 0; i < N; ++i) {
        auto * op = ops[i];
        if (op->num_results() == 0) {
            calibrated[i]                = CalibratedBudget{};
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
        if (calibration_cache != nullptr) {
            const auto entry = calibration_cache->Get(*op, *plan_it->second, op_tiles[i], tcm_buffer_size);
            calibrated[i]    = { entry.budget, entry.constant_buffers };
        } else {
            calibrated[i] = CalibratedLevelBytes(*op, *plan_it->second, op_tiles[i], tcm_buffer_size);
        }
        A_total += calibrated[i].budget.constant_buffer_size;
        B_total += calibrated[i].budget.temp_buffer_size;
    }

    // Unified simulation over ALL levels, one construction shared with
    // EvaluateUnifiedFootprint: level A per prepared tensor at [0, last_epoch],
    // level B per op at [N+i, N+i] with static bytes here, level C from dataflow.
    std::vector<LevelBytes> levels(N);
    for (int64_t i = 0; i < N; ++i) {
        levels[i].constant         = calibrated[i].budget.constant_buffer_size;
        levels[i].constant_buffers = calibrated[i].constant_buffers;
        levels[i].temp             = calibrated[i].budget.temp_buffer_size;
        if (ops[i]->num_results() != 0) {
            levels[i].preparation = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(*ops[i]))
                ->GetWorkerPreparation(*plans_by_op.at(ops[i]), *ops[i]);
        }
    }
    const GroupScratchIntervals built = BuildGroupScratchIntervals(ops, plans_by_op, op_tiles, levels, halos);
    const SpmdAllocationPlan    plan  = SimulateSpmdAllocation(built.intervals);

    result.constant_total          = A_total;
    result.temp_total              = B_total;
    result.intermediate_peak       = built.intermediate_peak;
    result.intermediate_live_by_op = built.intermediate_live_by_op;
    result.total                   = plan.peak_bytes;
    result.fits                    = result.total < tcm_buffer_size;
    result.schedule_available      = std::max<int64_t>(0, tcm_buffer_size - result.total);
    return result;
}

int64_t EvaluateUnifiedFootprint(const std::vector<::pir::Operation *> &                   ops,
                                 const std::vector<OperationTilePlan> &                    plans,
                                 const std::vector<std::vector<int64_t>> &                 temp_bytes_by_plan,
                                 int64_t                                                   tcm_buffer_size,
                                 const std::unordered_map<::pir::Operation *, GroupHalo> * halos,
                                 int64_t                                                   prepare_capacity,
                                 const std::vector<int64_t> *                              prepared_bytes_by_plan) {
    PADDLE_ENFORCE_EQ(temp_bytes_by_plan.size(), plans.size(),
                      ::common::errors::InvalidArgument(
                          "unified footprint needs one per-buffer level-B byte list per plan (got {} for {} plans)",
                          temp_bytes_by_plan.size(), plans.size()));
    std::vector<spe::ScheduledOpPhases> op_phases_by_plan;
    op_phases_by_plan.reserve(plans.size());
    for (const auto & buf_bytes : temp_bytes_by_plan) {
        spe::ScheduledOpPhases phases;
        phases.buffers.reserve(buf_bytes.size());
        for (int64_t bytes : buf_bytes) {
            phases.buffers.push_back({ bytes, 0, 0 });
        }
        op_phases_by_plan.push_back(std::move(phases));
    }
    std::vector<std::vector<int64_t>> prepared_buffers;
    const std::vector<std::vector<int64_t>> * prepared_buffers_ptr = nullptr;
    if (prepared_bytes_by_plan != nullptr) {
        PADDLE_ENFORCE_EQ(
            prepared_bytes_by_plan->size(), plans.size(),
            ::common::errors::InvalidArgument("unified footprint needs one prepared byte count per plan"));
        prepared_buffers.resize(plans.size());
        for (std::size_t i = 0; i < plans.size(); ++i) {
            PADDLE_ENFORCE_GE(
                (*prepared_bytes_by_plan)[i], 0,
                ::common::errors::InvalidArgument("unified footprint prepared bytes must be nonnegative"));
            if ((*prepared_bytes_by_plan)[i] > 0) {
                prepared_buffers[i].push_back((*prepared_bytes_by_plan)[i]);
            }
        }
        prepared_buffers_ptr = &prepared_buffers;
    }
    return EvaluateUnifiedFootprint(ops, plans, op_phases_by_plan, tcm_buffer_size, halos, prepare_capacity,
                                    prepared_buffers_ptr);
}

int64_t EvaluateUnifiedFootprint(const std::vector<::pir::Operation *> &                   ops,
                                 const std::vector<OperationTilePlan> &                    plans,
                                 const std::vector<spe::ScheduledOpPhases> &               op_phases_by_plan,
                                 int64_t                                                   tcm_buffer_size,
                                 const std::unordered_map<::pir::Operation *, GroupHalo> * halos,
                                 int64_t                                                   prepare_capacity,
                                 const std::vector<std::vector<int64_t>> *                 prepared_buffers_by_plan) {
    if (prepare_capacity < 0) {
        prepare_capacity = tcm_buffer_size;
    }
    PADDLE_ENFORCE_EQ(op_phases_by_plan.size(), plans.size(),
                      ::common::errors::InvalidArgument(
                          "unified footprint needs one scheduled phase entry per plan (got {} for {} plans)",
                          op_phases_by_plan.size(), plans.size()));
    for (const auto & phases : op_phases_by_plan) {
        PADDLE_ENFORCE_GE(phases.phase_count, 1,
                          ::common::errors::InvalidArgument("unified footprint phase_count must be positive"));
        PADDLE_ENFORCE_EQ(
            phases.input_last_phase >= 0 && phases.input_last_phase < phases.phase_count &&
                phases.output_first_phase >= 0 && phases.output_first_phase < phases.phase_count,
            true, ::common::errors::InvalidArgument("unified footprint phase anchor out of range"));
        for (const auto & buf : phases.buffers) {
            PADDLE_ENFORCE_EQ(
                buf.bytes >= 0 && buf.birth_phase >= 0 && buf.birth_phase <= buf.death_phase &&
                    buf.death_phase < phases.phase_count,
                true, ::common::errors::InvalidArgument("unified footprint buffer phase interval is invalid"));
        }
    }
    if (prepared_buffers_by_plan != nullptr) {
        PADDLE_ENFORCE_EQ(
            prepared_buffers_by_plan->size(), plans.size(),
            ::common::errors::InvalidArgument("unified footprint needs one prepared buffer list per plan"));
        for (const auto & bufs : *prepared_buffers_by_plan) {
            for (int64_t bytes : bufs) {
                PADDLE_ENFORCE_GE(
                    bytes, 0, ::common::errors::InvalidArgument("unified footprint prepared bytes must be nonnegative"));
            }
        }
    }
    std::unordered_map<const ::pir::Operation *, const OperationTilePlan *> plans_by_op;
    plans_by_op.reserve(plans.size());
    for (const auto & plan : plans) {
        PADDLE_ENFORCE_EQ(
            plans_by_op.emplace(plan.source_op, &plan).second, true,
            ::common::errors::InvalidArgument("unified footprint requires unique plan source operations"));
    }
    const int64_t                       N = static_cast<int64_t>(ops.size());
    std::vector<std::vector<int64_t>>   op_tiles(N);
    std::vector<LevelBytes>             levels(N);
    std::vector<spe::ScheduledOpPhases> ordered_phases(N);
    for (int64_t i = 0; i < N; ++i) {
        auto * op = ops[i];
        if (op->num_results() == 0) {
            op_tiles[i]                                 = { 1 };
            ordered_phases[static_cast<std::size_t>(i)] = spe::ScheduledOpPhases{};
            continue;
        }
        const auto plan_it = plans_by_op.find(op);
        PADDLE_ENFORCE_NE(plan_it, plans_by_op.end(),
                          ::common::errors::InvalidArgument("unified footprint is missing a plan for operation {}",
                                                            op->name()));
        // Phase and residency arrays are indexed by plans, independently of program-order ops.
        const auto plan_pos = static_cast<std::size_t>(plan_it->second - plans.data());
        op_tiles[i]         = BuildNominalTileShape(*plan_it->second);
        if (prepared_buffers_by_plan != nullptr) {
            levels[i].constant_buffers = (*prepared_buffers_by_plan)[plan_pos];
            int64_t sum                = 0;
            for (int64_t bytes : levels[i].constant_buffers) {
                sum += bytes;
            }
            levels[i].constant = sum;
        } else {
            const auto calibrated      = CalibratedLevelBytes(*op, *plan_it->second, op_tiles[i], prepare_capacity);
            levels[i].constant         = calibrated.budget.constant_buffer_size;
            levels[i].constant_buffers = calibrated.constant_buffers;
        }
        levels[i].preparation = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(*op))
            ->GetWorkerPreparation(*plan_it->second, *op);
        ordered_phases[static_cast<std::size_t>(i)] = op_phases_by_plan[plan_pos];
    }
    const GroupScratchIntervals built =
        BuildGroupScratchIntervals(ops, plans_by_op, op_tiles, levels, halos, &ordered_phases);
    return SimulateSpmdAllocation(built.intervals).peak_bytes;
}

}  // namespace cinn::hlir::framework
