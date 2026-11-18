// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_group_cost_model.h"
#include "paddle/cinn/hlir/framework/spine_tile_strategy.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"

namespace pir {
class Operation;
}

namespace cinn::utils {
class TaskPool;
}

namespace cinn::hlir::framework {

struct FusionCandidateScore {
    GroupCost                                                               cost;
    TileStrategy                                                            strategy;
    // Loop-schedule decision per op the search converged on for THIS strategy
    // (empty for ops with no declarable problem — their lowering re-solves with
    // the same declarer + budget and gets the same answer). The materialization
    // path carries these to the lowering so the emitted tile body is the one the
    // search priced, instead of a re-solve under drifted capacities.
    std::unordered_map<const ::pir::Operation *, spe::LoopScheduleDecision> loop_schedules;
    // The window ops' full feature plans (design §8.1): source + staging as the
    // search selected them, stamped alongside the decisions so the lowering
    // replays the SAME plan instead of re-deriving it from residency (and can
    // cross-validate the two, failing loud on any drift).
    std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan>      feature_plans;
    // Exact Level-B headroom used to solve each operation, including zero.
    std::unordered_map<const ::pir::Operation *, int64_t> operation_schedule_budgets;
};

struct FusionGroup {
    std::vector<::pir::Operation *>                                         ops;
    TileStrategy                                                            strategy;
    std::unordered_map<const ::pir::Operation *, spe::LoopScheduleDecision> loop_schedules;
    std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan>      feature_plans;
    // Exact Level-B headroom used to solve each operation, including zero.
    std::unordered_map<const ::pir::Operation *, int64_t> operation_schedule_budgets;
};

using FusionPredecessors = std::function<std::vector<::pir::Operation *>(::pir::Operation *)>;
using FusionHardCut      = std::function<bool(const std::vector<::pir::Operation *> &, ::pir::Operation *)>;
using FusionScore        = std::function<FusionCandidateScore(const std::vector<::pir::Operation *> &)>;
// Called once per scorer INSTANCE, so a caller that fans the interval scoring
// out can hand every worker task its own memo tables (see the scorer contract below).
using FusionScoreFactory = std::function<FusionScore()>;

// Minimize connected-interval partition cost independently over seeded Op BFS
// and seeded maximal-chain BFS (unique successor -> unique predecessor edges).
// Keep the original BFS optimum available and let it win equal total costs.
// Chains only change traversal order, never force fusion. Every appended Op
// needs a direct predecessor inside the current group; shared external inputs
// do not connect members. Semantic hard cuts bound both orders, while an
// infeasible strategy prefix does not cut larger candidates. Score each exact
// ordered candidate once, freeze only the winning partition, and verify its
// connected membership and forward inter-group dependencies before returning.
//
// `score_factory` is invoked once per scorer instance. Two contracts are
// required of a scorer, both of which the tile-compiler caches already satisfy:
//   * PURITY: score(candidate) depends on `candidate` alone, so every cache key
//     must contain every input the cached value depends on. (These caches are
//     already reused ACROSS intervals on the serial path — completeness is an
//     existing dependency, not a new one.)
//   * INSTANCE ISOLATION: a scorer is reused across rows by exactly one task and
//     distinct instances share nothing mutable.
// `pool == nullptr` scores every interval inline on the caller's thread.
std::vector<FusionGroup> SearchFusionGroups(const std::vector<::pir::Operation *> & ops,
                                            const FusionPredecessors &              predecessors,
                                            const FusionHardCut &                   hard_cut,
                                            const FusionScoreFactory &              score_factory,
                                            utils::TaskPool *                       pool = nullptr);

}  // namespace cinn::hlir::framework
