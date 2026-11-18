// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_fusion_search.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/utils/task_pool.h"
#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework {
namespace {

using PredecessorMap = std::unordered_map<::pir::Operation *, std::vector<::pir::Operation *>>;

// Contract only edges whose endpoints have no alternative path out/in. Chains
// change traversal granularity; interval enumeration still cuts at every Op.
std::vector<::pir::Operation *> BuildChainBfs(const std::vector<::pir::Operation *> & ops,
                                              const PredecessorMap &                  incoming,
                                              const PredecessorMap &                  successors) {
    std::vector<std::vector<::pir::Operation *>>        chains;
    std::unordered_map<::pir::Operation *, std::size_t> owner;
    for (auto * head : ops) {
        const auto & preds = incoming.at(head);
        if (preds.size() == 1 && successors.at(preds.front()).size() == 1) {
            continue;
        }
        const std::size_t id = chains.size();
        chains.emplace_back();
        for (auto * op = head;;) {
            PADDLE_ENFORCE_EQ(owner.emplace(op, id).second, true,
                              ::common::errors::InvalidArgument("fusion chain repeats an operation"));
            chains.back().push_back(op);
            const auto & next = successors.at(op);
            if (next.size() != 1 || incoming.at(next.front()).size() != 1) {
                break;
            }
            op = next.front();
        }
    }
    PADDLE_ENFORCE_EQ(owner.size(), ops.size(),
                      ::common::errors::InvalidArgument("fusion chains must cover an acyclic graph"));
    std::vector<std::vector<std::size_t>> outgoing(chains.size());
    for (auto * op : ops) {
        for (auto * pred : incoming.at(op)) {
            const auto source = owner.at(pred);
            const auto target = owner.at(op);
            if (source != target) {
                outgoing[source].push_back(target);
            }
        }
    }
    std::vector<std::size_t> pending(chains.size(), 0);
    for (auto & next : outgoing) {
        // Chain IDs follow original program order of their heads.
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        for (auto target : next) {
            ++pending[target];
        }
    }
    std::vector<std::size_t> roots;
    for (std::size_t id = 0; id < chains.size(); ++id) {
        if (pending[id] == 0) {
            roots.push_back(id);
        }
    }
    std::vector<::pir::Operation *> order;
    for (auto root : roots) {
        std::queue<std::size_t> ready;
        ready.push(root);
        while (!ready.empty()) {
            const auto id = ready.front();
            ready.pop();
            order.insert(order.end(), chains[id].begin(), chains[id].end());
            for (auto next : outgoing[id]) {
                PADDLE_ENFORCE_GT(pending[next], 0UL,
                                  ::common::errors::InvalidArgument("invalid fusion chain DAG indegree"));
                if (--pending[next] == 0) {
                    ready.push(next);
                }
            }
        }
    }
    PADDLE_ENFORCE_EQ(order.size(), ops.size(),
                      ::common::errors::InvalidArgument("fusion chain graph must be acyclic"));
    return order;
}

struct CandidateInterval {
    std::size_t order;
    std::size_t begin;
    std::size_t end;  // exclusive
};

// Verify the partition independently of scoring before PIR materialization.
// Each group is a topological interval with a connected insertion prefix;
// contracting these intervals must preserve every inter-group dependency.
void VerifyFusionPartition(const std::vector<::pir::Operation *> & ops,
                           const PredecessorMap &                  predecessors,
                           const std::vector<FusionGroup> &        groups) {
    std::unordered_map<::pir::Operation *, std::size_t> owners;
    for (std::size_t index = 0; index < groups.size(); ++index) {
        const auto & group = groups[index];
        PADDLE_ENFORCE_EQ(group.ops.empty(), false,
                          ::common::errors::InvalidArgument("fusion partition contains an empty group"));
        std::unordered_set<::pir::Operation *> members;
        for (auto * op : group.ops) {
            const auto found = predecessors.find(op);
            PADDLE_ENFORCE_NE(found, predecessors.end(),
                              ::common::errors::InvalidArgument("fusion partition contains an unknown operation"));
            const auto & incoming = found->second;
            PADDLE_ENFORCE_EQ(members.empty() || std::any_of(incoming.begin(), incoming.end(),
                                                             [&](auto * pred) { return members.count(pred) != 0; }),
                              true,
                              ::common::errors::InvalidArgument("fusion group has a disconnected insertion prefix"));
            PADDLE_ENFORCE_EQ(owners.emplace(op, index).second, true,
                              ::common::errors::InvalidArgument("fusion partition repeats an operation"));
            members.insert(op);
        }
    }
    PADDLE_ENFORCE_EQ(owners.size(), ops.size(),
                      ::common::errors::InvalidArgument("fusion partition omits an operation"));
    for (auto * op : ops) {
        for (auto * pred : predecessors.at(op)) {
            PADDLE_ENFORCE_LE(owners.at(pred), owners.at(op),
                              ::common::errors::InvalidArgument("fusion partition reverses a group dependency"));
        }
    }
}

}  // namespace

std::vector<FusionGroup> SearchFusionGroups(const std::vector<::pir::Operation *> & ops,
                                            const FusionPredecessors &              predecessors,
                                            const FusionHardCut &                   hard_cut,
                                            const FusionScoreFactory &              score_factory,
                                            utils::TaskPool *                       pool) {
    PADDLE_ENFORCE_EQ(ops.empty(), false, ::common::errors::InvalidArgument("fusion search requires operations"));
    std::unordered_set<::pir::Operation *> universe(ops.begin(), ops.end());
    PADDLE_ENFORCE_EQ(universe.size(), ops.size(),
                      ::common::errors::InvalidArgument("fusion search received duplicate operations"));
    std::unordered_map<::pir::Operation *, std::vector<::pir::Operation *>> successors;
    PredecessorMap                                                          incoming;
    std::unordered_map<::pir::Operation *, std::size_t>                     pending;
    std::vector<::pir::Operation *>                                         roots;
    for (auto * op : ops) {
        PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("fusion search received null operation"));
        successors.try_emplace(op);
        auto & unique_predecessors = incoming[op];
        for (auto * pred : predecessors(op)) {
            if (universe.count(pred) == 0) {
                continue;
            }
            if (std::find(unique_predecessors.begin(), unique_predecessors.end(), pred) != unique_predecessors.end()) {
                continue;
            }
            unique_predecessors.push_back(pred);
            successors[pred].push_back(op);
        }
        pending[op] = unique_predecessors.size();
        if (unique_predecessors.empty()) {
            roots.push_back(op);
        }
    }
    std::vector<::pir::Operation *> bfs;
    // Finish the ready frontier of one seed before introducing an independent
    // root. Interleaved chains A->A1, B->B1 become A,A1,B,B1; siblings within a
    // branch still use FIFO, and a join waits for every predecessor.
    for (auto * root : roots) {
        std::queue<::pir::Operation *> ready;
        ready.push(root);
        while (!ready.empty()) {
            auto * op = ready.front();
            ready.pop();
            bfs.push_back(op);
            for (auto * next : successors[op]) {
                PADDLE_ENFORCE_GT(pending[next], 0UL, ::common::errors::InvalidArgument("invalid fusion DAG indegree"));
                if (--pending[next] == 0) {
                    ready.push(next);
                }
            }
        }
    }
    PADDLE_ENFORCE_EQ(bfs.size(), ops.size(), ::common::errors::InvalidArgument("fusion graph must be acyclic"));

    std::vector<std::vector<::pir::Operation *>> orders{ std::move(bfs) };
    auto                                         chain_order = BuildChainBfs(ops, incoming, successors);
    if (chain_order != orders.front()) {
        orders.push_back(std::move(chain_order));
    }

    // Phase A: preserve the original interval set and add chain-BFS intervals.
    // Store spans, not a copy of every sequence (which would use O(n^3) space).
    // Rolling hashes only select buckets; exact ORDERED comparison resolves
    // collisions and preserves order-sensitive scorer semantics.
    std::vector<CandidateInterval>                            candidates;
    std::unordered_map<std::size_t, std::vector<std::size_t>> buckets;
    std::vector<std::vector<std::vector<std::size_t>>>        rows(orders.size());
    std::vector<std::vector<std::size_t>>                     work_rows;
    for (std::size_t order_id = 0; order_id < orders.size(); ++order_id) {
        const auto & order = orders[order_id];
        rows[order_id].resize(order.size());
        for (std::size_t begin = 0; begin < order.size(); ++begin) {
            work_rows.emplace_back();
            std::vector<::pir::Operation *>        candidate;
            std::unordered_set<::pir::Operation *> members;
            std::size_t                            hash = 0;
            for (std::size_t end = begin; end < order.size(); ++end) {
                if (!candidate.empty()) {
                    const auto & preds = incoming.at(order[end]);
                    const bool   connected =
                        std::any_of(preds.begin(), preds.end(), [&](auto * pred) { return members.count(pred) != 0; });
                    if (!connected || hard_cut(candidate, order[end])) {
                        break;
                    }
                }
                candidate.push_back(order[end]);
                members.insert(order[end]);
                hash               = hash * 31 + std::hash<::pir::Operation *>{}(order[end]);
                auto &      bucket = buckets[hash];
                auto        found  = std::find_if(bucket.begin(), bucket.end(), [&](auto id) {
                    const auto & span = candidates[id];
                    return span.end - span.begin == candidate.size() &&
                           std::equal(candidate.begin(), candidate.end(), orders[span.order].begin() + span.begin);
                });
                std::size_t id;
                if (found != bucket.end()) {
                    id = *found;
                } else {
                    id = candidates.size();
                    candidates.push_back({ order_id, begin, end + 1 });
                    bucket.push_back(id);
                    work_rows.back().push_back(id);
                }
                rows[order_id][begin].push_back(id);
            }
        }
    }

    // Phase B: each private scorer owns dynamically claimed rows; every unique
    // candidate has exactly one result slot. Errors are replayed in original
    // BFS begin order first, then added chain-BFS begin order.
    std::vector<FusionCandidateScore> scores(candidates.size());
    std::vector<std::exception_ptr>   row_errors(work_rows.size());
    std::atomic<std::size_t>          next_row{ 0 };
    const std::size_t                 scorer_count =
        std::min(work_rows.size(), static_cast<std::size_t>(pool != nullptr ? pool->threads() : 1));
    const auto score_start = std::chrono::steady_clock::now();
    utils::ParallelFor(pool, scorer_count, [&](std::size_t) {
        FusionScore scorer;
        for (;;) {
            const std::size_t row_id = next_row.fetch_add(1, std::memory_order_relaxed);
            if (row_id >= work_rows.size()) {
                break;
            }
            if (work_rows[row_id].empty()) {
                continue;
            }
            try {
                if (!scorer) {
                    scorer = score_factory();
                }
                std::vector<::pir::Operation *> candidate;
                for (auto id : work_rows[row_id]) {
                    const auto & span  = candidates[id];
                    const auto & order = orders[span.order];
                    candidate.insert(candidate.end(), order.begin() + span.begin + candidate.size(),
                                     order.begin() + span.end);
                    scores[id] = scorer(candidate);
                }
            } catch (...) {
                row_errors[row_id] = std::current_exception();
            }
        }
    });
    for (const auto & error : row_errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    VLOG(3) << "fusion_interval_score orders=" << orders.size() << " candidates=" << candidates.size()
            << " work_items=" << work_rows.size() << " scorers=" << scorer_count
            << " pool_workers=" << (pool != nullptr ? pool->size() : 0) << " ms="
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - score_start)
                   .count();

    // Phase C: optimize each traversal independently with the existing DP tie
    // rule. Keep full score payloads until the winning order is known; shared
    // candidates may be used by both partitions. Original BFS wins exact ties.
    double                   best_cost = std::numeric_limits<double>::infinity();
    std::vector<std::size_t> winning_candidates;
    for (std::size_t order_id = 0; order_id < orders.size(); ++order_id) {
        const auto &        order = orders[order_id];
        std::vector<double> costs(order.size() + 1, std::numeric_limits<double>::infinity());
        std::vector<std::pair<std::size_t, std::size_t>> frozen(order.size() + 1);
        costs[0] = 0;
        for (std::size_t begin = 0; begin < order.size(); ++begin) {
            for (std::size_t k = 0; k < rows[order_id][begin].size(); ++k) {
                const auto   id     = rows[order_id][begin][k];
                const auto   end    = begin + k + 1;
                const auto & result = scores[id];
                if (k == 0) {
                    PADDLE_ENFORCE_EQ(
                        std::isfinite(result.cost.total), true,
                        ::common::errors::ResourceExhausted("single-operation fusion group does not fit: op '%s'",
                                                            order[begin]->name().c_str()));
                }
                VLOG(4) << "fusion order=" << order_id << " interval=[" << begin << "," << end - 1
                        << "] cost=" << result.cost.total << " ddr=" << result.cost.ddr_time
                        << " tcm=" << result.cost.tcm_time << " compute=" << result.cost.compute_time;
                const double total = costs[begin] + result.cost.total;
                if (total < costs[end]) {
                    costs[end]  = total;
                    frozen[end] = { begin, id };
                }
            }
        }
        VLOG(3) << "fusion_partition order=" << order_id << " cost=" << costs.back();
        if (costs.back() < best_cost) {
            best_cost = costs.back();
            winning_candidates.clear();
            for (std::size_t end = order.size(); end > 0;) {
                const auto [begin, id] = frozen[end];
                winning_candidates.push_back(id);
                end = begin;
            }
        }
    }
    PADDLE_ENFORCE_EQ(winning_candidates.empty(), false,
                      ::common::errors::ResourceExhausted("fusion partition has no finite total cost"));
    std::reverse(winning_candidates.begin(), winning_candidates.end());
    std::vector<FusionGroup> groups;
    for (auto id : winning_candidates) {
        const auto & span     = candidates[id];
        const auto & order    = orders[span.order];
        auto &       decision = scores[id];
        groups.push_back(FusionGroup{
            {order.begin() + span.begin, order.begin() + span.end},
            decision.strategy,
            std::move(decision.loop_schedules),
            std::move(decision.feature_plans),
            std::move(decision.operation_schedule_budgets)
        });
    }
    VerifyFusionPartition(ops, incoming, groups);
    return groups;
}

}  // namespace cinn::hlir::framework
