// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/loop_schedule.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::spe {

namespace {

bool DependsOn(const std::vector<ir::Var> & deps, const ir::Var & v) {
    for (const ir::Var & d : deps) {
        if (d->name == v->name) {
            return true;
        }
    }
    return false;
}

bool ReadsBuffer(const SpeCallDecl & c, const std::string & name) {
    for (const std::string & r : c.reads) {
        if (r == name) {
            return true;
        }
    }
    return false;
}

std::vector<ir::Var> CollectRuntimeDeps(const SpeCallDecl & call, const std::vector<LoopAxis> & axes) {
    std::vector<ir::Var> result;
    auto collect = [&](const ir::Expr & expression) {
        if (!expression.defined()) return;
        const auto vars = ir::ir_utils::CollectIRNodesInOrder(
            expression, [](const ir::Expr * node) { return node->As<ir::_Var_>() != nullptr; });
        for (const ir::Expr & var_expr : vars) {
            const auto * var = var_expr.As<ir::_Var_>();
            if (var == nullptr) continue;
            for (const LoopAxis & axis : axes) {
                if (axis.var->name == var->name && !DependsOn(result, axis.var)) {
                    result.push_back(axis.var);
                }
            }
        }
    };
    if (!call.lowered_stmts.empty()) {
        const auto vars = ir::ir_utils::CollectIRNodes(ir::stmt::BlockRef(call.lowered_stmts),
            [](const ir::Expr * node) { return node->As<ir::_Var_>() != nullptr; });
        for (const auto & var : vars) { collect(var); }
    }
    if (!call.call.defined()) return result;
    const auto * ir_call = call.call.As<ir::Call>();
    if (ir_call == nullptr) return result;
    for (const ir::Expr & expression : ir_call->read_args) collect(expression);
    for (const ir::Expr & expression : ir_call->write_args) collect(expression);
    return result;
}

// Axis index into `axes` by loop-var name; npos when absent.
std::size_t AxisIndex(const std::vector<LoopAxis> & axes, const ir::Var & v) {
    for (std::size_t i = 0; i < axes.size(); ++i) {
        if (axes[i].var->name == v->name) {
            return i;
        }
    }
    return std::numeric_limits<std::size_t>::max();
}

// RAW hazard between an outer axis `vi` and an inner axis `vj`: a scratch buffer
// written by a call that depends on vi-but-not-vj and read by a call that depends
// on vj-but-not-vi would be read-before-write after the swap.
bool HasRawHazard(const std::vector<SpeCallDecl> & calls, const ir::Var & vi, const ir::Var & vj) {
    for (const SpeCallDecl & cw : calls) {
        if (cw.writes.empty() || !DependsOn(cw.loop_deps, vi) || DependsOn(cw.loop_deps, vj)) {
            continue;
        }
        for (const std::string & X : cw.writes) {
            for (const SpeCallDecl & cr : calls) {
                if (!ReadsBuffer(cr, X)) {
                    continue;
                }
                if (DependsOn(cr.loop_deps, vj) && !DependsOn(cr.loop_deps, vi)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Collect the block-axis slots (indices into `axes`) and their iteration counts.
// Fails (returns false) when any block extent is non-constant, so the solver can
// fall back to the default order instead of guessing.
bool CollectBlockAxes(const std::vector<LoopAxis> & axes,
                      std::vector<std::size_t> &     slots,
                      std::vector<int64_t> &         iters) {
    for (std::size_t i = 0; i < axes.size(); ++i) {
        if (axes[i].block > 0) {
            if (!axes[i].extent.is_constant()) {
                return false;
            }
            const int64_t extent = axes[i].extent.as_int64();
            if (extent <= 0) {
                return false;
            }
            slots.push_back(i);
            iters.push_back((extent + axes[i].block - 1) / axes[i].block);
        }
    }
    return true;
}

// Per-block-axis macro-step multiples, keyed by axis name (1 = base block).
// Derived from a solved decision's `steps`, or all-1 for an empty decision.
std::unordered_map<std::string, int64_t> ScaleByName(const std::vector<LoopAxis> &    axes,
                                                     const LoopScheduleDecision & decision) {
    std::unordered_map<std::string, int64_t> scales;
    for (const LoopAxis & ax : axes) {
        if (ax.block > 0) {
            scales[ax.var->name] = 1;
        }
    }
    for (const AxisStep & step : decision.steps) {
        for (const LoopAxis & ax : axes) {
            if (ax.block > 0 && ax.var->name == step.axis->name) {
                scales[step.axis->name] = step.value / ax.block;
                break;
            }
        }
    }
    return scales;
}

}  // namespace

LoopScheduleProblem DeclareLoopSchedule(std::vector<SpeCallDecl> calls,
                                        std::vector<LoopAxis> axes,
                                        std::vector<ScratchFootprint> footprints) {
    return {std::move(calls), std::move(axes), std::move(footprints)};
}

void WidenLoopScheduleForOutputHalo(LoopScheduleProblem *        problem,
                                    const std::vector<int64_t> & before,
                                    const std::vector<int64_t> & after) {
    PADDLE_ENFORCE_NOT_NULL(problem, ::common::errors::InvalidArgument("loop schedule problem is null"));
    PADDLE_ENFORCE_EQ(before.size(), after.size(), ::common::errors::InvalidArgument("output halo rank mismatch"));
    for (LoopAxis & axis : problem->axes) {
        if (axis.output_axis < 0) {
            continue;
        }
        const auto output_axis = static_cast<std::size_t>(axis.output_axis);
        PADDLE_ENFORCE_LT(output_axis, before.size(),
                          ::common::errors::InvalidArgument("loop axis output mapping is out of range"));
        PADDLE_ENFORCE_GE(before[output_axis], 0,
                          ::common::errors::InvalidArgument("output halo before must be non-negative"));
        PADDLE_ENFORCE_GE(after[output_axis], 0,
                          ::common::errors::InvalidArgument("output halo after must be non-negative"));
        if (before[output_axis] == 0 && after[output_axis] == 0) {
            continue;
        }
        // Fold constant + constant back into a constant: ir::Add::Make never
        // simplifies, so a widened block axis silently became a symbolic
        // expression, CollectBlockAxes rejected the whole problem, and the
        // solve returned ZERO traffic while the lowering replayed the default
        // (declaration-order, base-step) decision — the op's weight/bias
        // staging was then priced at 0 in per-block mode (it is skipped by the
        // boundary ledger as "scheduled"), which inverted the group's
        // prepare-vs-per-block comparison.
        if (axis.extent.is_constant()) {
            axis.extent = ir::Expr(axis.extent.as_int64() + before[output_axis] + after[output_axis]);
        } else {
            axis.extent = ir::Add::Make(axis.extent, ir::Expr(before[output_axis] + after[output_axis]));
        }
        ConstrainLoopAxisForHalo(&axis);
    }
}

void ConstrainLoopAxisForHalo(LoopAxis * axis) {
    PADDLE_ENFORCE_NOT_NULL(axis, ::common::errors::InvalidArgument("loop axis is null"));
    if (axis->block > 0 && !axis->allow_macro_steps_with_halo) {
        PADDLE_ENFORCE_EQ(axis->block, 1,
                          ::common::errors::InvalidArgument(
                              "halo-constrained axis must retain base block 1, got {}", axis->block));
        axis->max_scale = 1;
    }
}

LoopScheduleDecision SolveLoopSchedule(const LoopScheduleProblem & problem,
                                       std::size_t shared_mem_size) {
    return SolveLoopScheduleScored(problem, shared_mem_size).decision;
}

int64_t EvaluateScratchFootprint(const LoopScheduleProblem & problem,
                                 const LoopScheduleDecision & decision) {
    int64_t total = 0;
    for (const auto & [name, bytes] : EvaluateScratchFootprintByBuffer(problem, decision)) {
        (void)name;
        total += bytes;
    }
    return total;
}

std::vector<std::pair<std::string, int64_t>> EvaluateScratchFootprintByBuffer(
    const LoopScheduleProblem & problem, const LoopScheduleDecision & decision) {
    // A step that is not a whole multiple of the axis's base block used to be
    // silently floor-divided by ScaleByName, decoupling the evaluated bytes
    // from what the apply side emits — fail loud instead.
    for (const AxisStep & step : decision.steps) {
        for (const LoopAxis & ax : problem.axes) {
            if (ax.block > 0 && ax.var->name == step.axis->name) {
                PADDLE_ENFORCE_EQ(step.value % ax.block, 0,
                                  ::common::errors::InvalidArgument(
                                      "macro step {} on axis '{}' is not a multiple of its base block {}",
                                      step.value, step.axis->name, ax.block));
                break;
            }
        }
    }
    const auto scales = ScaleByName(problem.axes, decision);
    std::vector<std::pair<std::string, int64_t>> by_buffer;
    by_buffer.reserve(problem.footprints.size());
    for (const auto & footprint : problem.footprints) {
        int64_t bytes = footprint.base_bytes;
        PADDLE_ENFORCE_EQ(footprint.scale_bytes.size(), footprint.scale_axes.size(),
                          ::common::errors::InvalidArgument("scratch footprint scale rank mismatch"));
        for (std::size_t i = 0; i < footprint.scale_axes.size(); ++i) {
            const auto it = scales.find(footprint.scale_axes[i]->name);
            PADDLE_ENFORCE_NE(it, scales.end(),
                              ::common::errors::InvalidArgument(
                                  "scratch scale axis '{}' is not a block axis", footprint.scale_axes[i]->name));
            bytes += footprint.scale_bytes[i] * (it->second - 1);
        }
        by_buffer.emplace_back(footprint.buffer, bytes);
    }
    return by_buffer;
}

ScheduledOpPhases EvaluateScratchPhases(const LoopScheduleProblem &  problem,
                                        const LoopScheduleDecision & decision) {
    const auto        by_buffer = EvaluateScratchFootprintByBuffer(problem, decision);
    ScheduledOpPhases phases;
    phases.buffers.reserve(by_buffer.size());

    if (problem.calls.empty()) {
        for (const auto & [name, bytes] : by_buffer) {
            (void) name;
            phases.buffers.push_back({ bytes, 0, 0 });
        }
        return phases;
    }

    // Mirror ApplyLoopSchedule + SpmdAllocTempBuffersPass::WalkOps:
    // every call with empty loop_deps emits a sequential top-level statement
    // (its own epoch 0..P-1); all calls with non-empty loop_deps sit inside one
    // compute For nest and share one conservative epoch P.
    int64_t preamble_count = 0;
    bool    has_loop_phase = false;
    for (const SpeCallDecl & call : problem.calls) {
        if (call.loop_deps.empty()) {
            ++preamble_count;
        } else {
            has_loop_phase = true;
        }
    }
    const int64_t        loop_phase  = preamble_count;
    const int64_t        phase_count = std::max<int64_t>(1, preamble_count + (has_loop_phase ? 1 : 0));
    const int64_t        last_phase  = phase_count - 1;
    std::vector<int64_t> call_phase(problem.calls.size(), 0);
    int64_t              next_preamble = 0;
    for (std::size_t c = 0; c < problem.calls.size(); ++c) {
        if (problem.calls[c].loop_deps.empty()) {
            call_phase[c] = next_preamble++;
        } else {
            call_phase[c] = loop_phase;
        }
    }

    int64_t input_last_phase   = -1;
    int64_t output_first_phase = std::numeric_limits<int64_t>::max();
    for (std::size_t c = 0; c < problem.calls.size(); ++c) {
        const SpeCallDecl & call = problem.calls[c];
        const int64_t       p    = call_phase[c];
        if (!call.tcm_tensor_reads.empty()) {
            input_last_phase = std::max(input_last_phase, p);
        }
        if (call.id == "compute" || call.writes_disjoint_output || call.compute_ops > 0) {
            output_first_phase = std::min(output_first_phase, p);
        }
    }

    phases.phase_count        = phase_count;
    phases.input_last_phase   = input_last_phase >= 0 ? input_last_phase : last_phase;
    phases.output_first_phase = output_first_phase != std::numeric_limits<int64_t>::max()
                                    ? output_first_phase
                                    : (has_loop_phase ? loop_phase : 0);

    for (const auto & [name, bytes] : by_buffer) {
        int64_t first_access = std::numeric_limits<int64_t>::max();
        int64_t last_access  = -1;
        bool    has_write    = false;
        bool    has_read     = false;
        for (std::size_t c = 0; c < problem.calls.size(); ++c) {
            const SpeCallDecl & call = problem.calls[c];
            const int64_t       p    = call_phase[c];
            if (std::find(call.writes.begin(), call.writes.end(), name) != call.writes.end()) {
                has_write    = true;
                first_access = std::min(first_access, p);
                last_access  = std::max(last_access, p);
            }
            if (std::find(call.reads.begin(), call.reads.end(), name) != call.reads.end()) {
                has_read     = true;
                first_access = std::min(first_access, p);
                last_access  = std::max(last_access, p);
            }
        }
        int64_t birth = 0;
        int64_t death = last_phase;
        if (has_read) {
            birth = first_access;
            death = last_access;
        } else if (has_write) {
            // A preamble-written scratch buffer with no explicit reader (e.g.
            // bias_pad consumed implicitly by the compute epilogue) stays live
            // through the final phase.
            birth = first_access;
            death = std::max(last_access, last_phase);
        }
        phases.buffers.push_back({ bytes, birth, death });
    }
    return phases;
}

std::vector<bool> DeriveSwappableAxes(const std::vector<SpeCallDecl> & calls,
                                      const std::vector<LoopAxis> &    axes) {
    const std::size_t n = axes.size();
    std::vector<bool> swappable(n > 1 ? n - 1 : 0, true);

    // Locked axes: a compute call (writes the group output, no loop-local scratch)
    // that did NOT declare `writes_disjoint_output` is order-sensitive — its
    // dependent axes must not move.
    std::vector<bool> locked(n, false);
    for (const SpeCallDecl & c : calls) {
        if (c.writes.empty() && !c.reads.empty() && !c.writes_disjoint_output) {
            for (const ir::Var & v : c.loop_deps) {
                const std::size_t idx = AxisIndex(axes, v);
                if (idx != std::numeric_limits<std::size_t>::max()) {
                    locked[idx] = true;
                }
            }
        }
    }

    for (std::size_t i = 0; i + 1 < n; ++i) {
        const bool a_block = axes[i].block > 0;
        const bool b_block = axes[i + 1].block > 0;
        // Element axes keep their declared relative order.
        if (!a_block && !b_block) {
            swappable[i] = false;
            continue;
        }
        // A block axis crossing an element axis needs `allow_interchange`.
        if (!a_block && b_block && !axes[i + 1].allow_interchange) {
            swappable[i] = false;
            continue;
        }
        if (a_block && !b_block && !axes[i].allow_interchange) {
            swappable[i] = false;
            continue;
        }
        if (locked[i] || locked[i + 1]) {
            swappable[i] = false;
            continue;
        }
        if (HasRawHazard(calls, axes[i].var, axes[i + 1].var)) {
            swappable[i] = false;
        }
    }
    return swappable;
}

namespace {

// All legal axis orders reachable from the declaration order through adjacent
// swaps permitted by DeriveSwappableAxes. BFS over the swap graph; each order is
// a permutation of axis indices (into `axes`). This enumerates the reorderings
// directly (no full-permutation scan), so the swap legality prunes the space as
// it grows.
std::vector<std::vector<std::size_t>> EnumerateLegalOrders(const std::vector<SpeCallDecl> & calls,
                                                           const std::vector<LoopAxis> &    axes) {
    const std::size_t n = axes.size();
    std::vector<std::size_t> start(n);
    std::iota(start.begin(), start.end(), 0);

    std::vector<std::vector<std::size_t>> orders;
    std::set<std::vector<std::size_t>>    seen;
    std::deque<std::vector<std::size_t>>  queue;
    queue.push_back(start);
    seen.insert(start);

    while (!queue.empty()) {
        std::vector<std::size_t> cur = queue.front();
        queue.pop_front();
        orders.push_back(cur);

        std::vector<LoopAxis> ordered;
        ordered.reserve(n);
        for (std::size_t idx : cur) {
            ordered.push_back(axes[idx]);
        }
        const auto sw = DeriveSwappableAxes(calls, ordered);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            if (!sw[i]) {
                continue;
            }
            std::vector<std::size_t> nxt = cur;
            std::swap(nxt[i], nxt[i + 1]);
            if (seen.insert(nxt).second) {
                queue.push_back(std::move(nxt));
            }
        }
    }
    return orders;
}

// Physical access ledger of one (full-axis-order, macro-step) pair. Placement
// determines execution count; each access declares its own per-call volume.
// Allocation footprint is used only as the exact current scratch-buffer size,
// never as a one-shot proxy for the whole tile body.
LoopScheduleTraffic TrafficOfOrder(const std::vector<SpeCallDecl> &                 calls,
                                   const std::vector<LoopAxis> &                    ordered,
                                   const std::vector<ScratchFootprint> &            footprints,
                                   const std::unordered_map<std::string, int64_t> & scale_by_name,
                                   const std::unordered_map<std::string, int64_t> & iter_by_name) {
    auto footprint_bytes = [&](const std::string & name) {
        for (const auto & fp : footprints) {
            if (fp.buffer != name) continue;
            int64_t bytes = fp.base_bytes;
            for (std::size_t i = 0; i < fp.scale_axes.size(); ++i) {
                const auto it = scale_by_name.find(fp.scale_axes[i]->name);
                const int64_t scale = it == scale_by_name.end() ? 1 : it->second;
                bytes += fp.scale_bytes[i] * (scale - 1);
            }
            return bytes;
        }
        return int64_t{0};
    };
    LoopScheduleTraffic traffic;
    for (const SpeCallDecl & call : calls) {
        int placement = -1;
        for (const ir::Var & v : call.loop_deps) {
            for (std::size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i].var->name == v->name) {
                    placement = std::max(placement, static_cast<int>(i));
                    break;
                }
            }
        }
        // Iteration count of every axis at/above this call's placement, the
        // element axes included (an element axis between two block axes is NOT a
        // common factor and must be counted). A call with NO loop deps sits
        // above every loop and executes ONCE per tile body (factor 1); folding
        // ordered[0]'s extent in (the n axis) used to over-count such calls —
        // epilogue_init today — by n_batch.
        int64_t factor = 1;
        for (int i = 0; i <= placement; ++i) {
            if (ordered[static_cast<std::size_t>(i)].block > 0) {
                const auto it = iter_by_name.find(ordered[static_cast<std::size_t>(i)].var->name);
                if (it != iter_by_name.end()) {
                    factor *= it->second;
                }
            } else if (ordered[static_cast<std::size_t>(i)].extent.is_constant()) {
                factor *= ordered[static_cast<std::size_t>(i)].extent.as_int64();
            }
        }
        // A macro call still visits each active microblock inside the kernel.
        // Clip access multiplicity independently from its allocation footprint.
        const auto volume = [&](int64_t base, const std::vector<ir::Var> & scales,
                                const std::vector<ir::Var> & clipped) {
            int64_t               count = factor;
            std::set<std::string> names, clipped_names;
            for (const auto & axis : scales) {
                PADDLE_ENFORCE_EQ(axis.defined() && names.insert(axis->name).second, true,
                                  ::common::errors::InvalidArgument("duplicate or undefined access scale axis"));
            }
            for (const auto & axis : clipped) {
                PADDLE_ENFORCE_EQ(
                    axis.defined() && names.count(axis->name) && clipped_names.insert(axis->name).second, true,
                    ::common::errors::InvalidArgument("clipped access axis must be a unique scaled axis"));
            }
            for (const auto & axis : scales) {
                const auto declared = std::find_if(ordered.begin(), ordered.end(),
                                                   [&](const LoopAxis & a) { return a.var->name == axis->name; });
                PADDLE_ENFORCE_EQ(declared != ordered.end() && declared->block > 0, true,
                                  ::common::errors::InvalidArgument("access scale requires a declared block axis"));
                if (DependsOn(clipped, axis)) {
                    const auto iterations = iter_by_name.find(axis->name);
                    PADDLE_ENFORCE_EQ(
                        DependsOn(call.loop_deps, axis) && declared->extent.is_constant() &&
                            declared->extent.as_int64() > 0 && iterations != iter_by_name.end() &&
                            iterations->second > 0,
                        true, ::common::errors::InvalidArgument("clipped access requires a static loop dependency"));
                    count /= iterations->second;
                    base *= (declared->extent.as_int64() + declared->block - 1) / declared->block;
                } else {
                    const auto it = scale_by_name.find(axis->name);
                    if (it != scale_by_name.end()) {
                        base *= it->second;
                    }
                }
            }
            return base * count;
        };
        PADDLE_ENFORCE_EQ(call.read_scale_axes.empty() || call.read_scale_axes.size() == call.reads.size(), true,
                          ::common::errors::InvalidArgument("scratch read scales must align with read slots"));
        PADDLE_ENFORCE_EQ(
            call.read_tail_clipped_axes.empty() || call.read_tail_clipped_axes.size() == call.reads.size(), true,
            ::common::errors::InvalidArgument("scratch read clipping must align with read slots"));
        PADDLE_ENFORCE_EQ(
            call.write_tail_clipped_axes.empty() || call.write_tail_clipped_axes.size() == call.writes.size(), true,
            ::common::errors::InvalidArgument("scratch write clipping must align with write slots"));
        int64_t write_bytes = 0;
        for (std::size_t w = 0; w < call.writes.size(); ++w) {
            if (!call.write_tail_clipped_axes.empty() && !call.write_tail_clipped_axes[w].empty()) {
                PADDLE_ENFORCE_EQ(
                    w < call.write_numel.size() && call.write_numel[w] > 0 && w < call.write_scale.size() &&
                        call.write_scale[w].defined(),
                    true, ::common::errors::InvalidArgument("clipped write requires an explicit scaled volume"));
                write_bytes += volume(call.write_numel[w], { call.write_scale[w] }, call.write_tail_clipped_axes[w]) *
                               call.access_elem_bytes;
            } else {
                write_bytes += footprint_bytes(call.writes[w]) * factor;
            }
        }
        traffic.tcm_write_bytes += write_bytes;
        traffic.operation_cost_bytes += write_bytes * std::max<int64_t>(0, call.write_cost - 1);
        PADDLE_ENFORCE_GE(call.operation_bytes, 0,
                          ::common::errors::InvalidArgument("operation work must be nonnegative"));
        traffic.operation_cost_bytes +=
            volume(call.operation_bytes, call.operation_scale_axes, call.operation_tail_clipped_axes);

        for (std::size_t r = 0; r < call.reads.size(); ++r) {
            const int64_t numel = r < call.read_numel.size() ? call.read_numel[r] : 0;
            if (numel > 0) {
                std::vector<ir::Var> scales;
                if (!call.read_scale_axes.empty()) {
                    scales = call.read_scale_axes[r];
                } else if (r < call.read_scale.size() && call.read_scale[r].defined()) {
                    scales = { call.read_scale[r] };
                }
                const int64_t bytes = r < call.read_elem_bytes.size() && call.read_elem_bytes[r] > 0 ?
                                          call.read_elem_bytes[r] :
                                          call.access_elem_bytes;
                traffic.tcm_read_bytes += volume(numel, scales,
                                                 call.read_tail_clipped_axes.empty() ? std::vector<ir::Var>{} :
                                                                                       call.read_tail_clipped_axes[r]) *
                                          bytes;
            } else {
                PADDLE_ENFORCE_EQ((call.read_scale_axes.empty() || call.read_scale_axes[r].empty()) &&
                                      (call.read_tail_clipped_axes.empty() || call.read_tail_clipped_axes[r].empty()),
                                  true,
                                  ::common::errors::InvalidArgument("scaled scratch reads need an explicit volume"));
                traffic.tcm_read_bytes += footprint_bytes(call.reads[r]) * factor;
            }
        }
        const auto external_bytes = [&](const ExternalReadAccess & access) {
            if (!access.footprint.empty()) {
                PADDLE_ENFORCE_EQ(access.tail_clipped_axes.empty(), true,
                                  ::common::errors::InvalidArgument("clipped reads need an explicit volume"));
                return footprint_bytes(access.footprint) * factor;
            }
            const auto bytes = access.elem_bytes > 0 ? access.elem_bytes : call.access_elem_bytes;
            return volume(access.numel, access.scale_axes, access.tail_clipped_axes) * bytes;
        };
        for (const auto & access : call.ddr_reads) {
            traffic.ddr_read_bytes += external_bytes(access);
        }
        for (const auto & access : call.tcm_tensor_reads) {
            traffic.tcm_read_bytes += external_bytes(access);
        }
        traffic.compute_ops += volume(call.compute_ops, call.compute_scale_axes, call.compute_tail_clipped_axes);
        // Kernel launch/epilogue setup is a real per-call cost even when all
        // operands are external. Express it in byte-equivalent units so it can
        // be compared with the declared traffic without a dimensionless term.
        if (call.writes.empty() && (!call.reads.empty() || !call.ddr_reads.empty() || !call.tcm_tensor_reads.empty())) {
            traffic.operation_cost_bytes += kComputeCallCost * call.access_elem_bytes * factor;
        }
    }
    return traffic;
}

double CostOfTraffic(const LoopScheduleTraffic & traffic, const LoopScheduleCostModel & model) {
    return traffic.ddr_read_bytes * model.ddr_seconds_per_byte +
           (traffic.tcm_read_bytes + traffic.tcm_write_bytes) * model.tcm_seconds_per_byte +
           traffic.operation_cost_bytes * model.operation_seconds_per_byte +
           traffic.compute_ops * model.compute_seconds_per_op;
}

// Whether the macro-step combination keeps every scratch footprint within the
// shared buffer. `scale_by_name` keyed by axis name; each footprint is inflated
// to base_bytes + sum(scale_bytes[i] * (scale[axis_i] - 1)).
bool FitsInSharedMem(const std::vector<ScratchFootprint> &                  footprints,
                     const std::unordered_map<std::string, int64_t> &       scale_by_name,
                     std::size_t                                           shared_mem_size) {
    int64_t total = 0;
    for (const ScratchFootprint & fp : footprints) {
        int64_t bytes = fp.base_bytes;
        for (std::size_t i = 0; i < fp.scale_axes.size(); ++i) {
            const auto   it    = scale_by_name.find(fp.scale_axes[i]->name);
            const int64_t scale = (it != scale_by_name.end()) ? it->second : 1;
            bytes += (i < fp.scale_bytes.size() ? fp.scale_bytes[i] : 0) * (scale - 1);
        }
        total += bytes;
        if (total > static_cast<int64_t>(shared_mem_size)) {
            return false;
        }
    }
    return true;
}

}  // namespace

LoopScheduleTraffic EvaluateLoopScheduleTraffic(const LoopScheduleProblem &  problem,
                                                const LoopScheduleDecision & decision) {
    // Reuse the footprint evaluator's step validation (whole multiples, known
    // scratch scale axes) before interpreting the same decision as traffic.
    EvaluateScratchFootprintByBuffer(problem, decision);

    std::vector<LoopAxis> ordered = problem.axes;
    if (!decision.axis_order.empty()) {
        PADDLE_ENFORCE_EQ(
            decision.axis_order.size(), problem.axes.size(),
            ::common::errors::InvalidArgument("traffic decision axis_order size does not match the problem"));
        ordered.clear();
        ordered.reserve(problem.axes.size());
        for (const ir::Var & axis : decision.axis_order) {
            const auto it = std::find_if(problem.axes.begin(), problem.axes.end(),
                                         [&](const LoopAxis & candidate) { return candidate.var->name == axis->name; });
            PADDLE_ENFORCE_NE(
                it, problem.axes.end(),
                ::common::errors::InvalidArgument("traffic decision references unknown axis '{}'", axis->name));
            ordered.push_back(*it);
        }
    }

    const auto                               scales = ScaleByName(problem.axes, decision);
    std::unordered_map<std::string, int64_t> iters;
    for (const LoopAxis & axis : problem.axes) {
        if (axis.block <= 0) {
            continue;
        }
        PADDLE_ENFORCE_EQ(
            axis.extent.is_constant(), true,
            ::common::errors::InvalidArgument("cannot evaluate traffic for dynamic block axis '{}'", axis.var->name));
        const auto    scale_it = scales.find(axis.var->name);
        const int64_t scale    = scale_it == scales.end() ? 1 : scale_it->second;
        const int64_t step     = axis.block * scale;
        const int64_t extent   = axis.extent.as_int64();
        PADDLE_ENFORCE_GT(
            step, 0,
            ::common::errors::InvalidArgument("traffic decision has non-positive step on axis '{}'", axis.var->name));
        PADDLE_ENFORCE_GT(
            extent, 0,
            ::common::errors::InvalidArgument("traffic decision has non-positive extent on axis '{}'", axis.var->name));
        iters[axis.var->name] = (extent + step - 1) / step;
    }
    return TrafficOfOrder(problem.calls, ordered, problem.footprints, scales, iters);
}

LoopScheduleDecision SolveLoopSchedule(const std::vector<SpeCallDecl> &      calls,
                                       const std::vector<LoopAxis> &         axes,
                                       const std::vector<ScratchFootprint> & footprints,
                                       std::size_t                          shared_mem_size) {
    return SolveLoopScheduleScored(LoopScheduleProblem{ calls, axes, footprints }, shared_mem_size).decision;
}

// Equal-cost tie-break: prefer block axes further OUTER. A scratch producer's
// placement factor multiplies by the iteration count of every axis above it; a
// degenerate element axis (batch n == 1) contributes exactly 1, so two orders
// that differ only in whether a block axis sits above or below that element axis
// are priced identically — e.g. [oc, n, h, wi] vs [n, oc, h, wi]. Summing block-
// axis positions (lower = more outer) breaks that tie toward the outer extreme,
// which is also the strictly cheaper order once n > 1, so this only ever fires
// on the n == 1 degeneracy (and keeps the two legal extremes — oc outermost /
// oc innermost — the canonical winners).
int64_t BlockOuterScore(const std::vector<LoopAxis> & ordered) {
    int64_t score = 0;
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        if (ordered[i].block > 0) {
            score += static_cast<int64_t>(i);
        }
    }
    return score;
}

SolvedSchedule SolveLoopScheduleScored(const LoopScheduleProblem &   problem,
                                       std::size_t                   shared_mem_size,
                                       const LoopScheduleCostModel & cost_model) {
    const std::vector<SpeCallDecl> &      calls = problem.calls;
    const std::vector<LoopAxis> &         axes  = problem.axes;
    const std::vector<ScratchFootprint> & footprints = problem.footprints;
    LoopScheduleDecision                  decision;
    decision.staged_read_operands = problem.staged_read_operands;

    // Fail loud at SOLVE time: a call whose declared loop_deps reference an
    // axis outside `axes` used to be silently skipped by the cost model while
    // the apply side enforced it — a declarer/axes desynchronization must not
    // produce a silently-wrong decision.
    for (const SpeCallDecl & call : calls) {
        for (const ir::Var & v : call.loop_deps) {
            PADDLE_ENFORCE_NE(AxisIndex(axes, v), std::numeric_limits<std::size_t>::max(),
                              ::common::errors::InvalidArgument(
                                  "loop-schedule call '{}' declares a dependency on unknown axis '{}'", call.id,
                                  v->name));
        }
    }

    // Every element loop contributes to call placement/execution counts, even
    // when block axes are present. Unknown extents cannot be priced as one.
    for (const auto & axis : axes) {
        if (axis.block <= 0 && (!axis.extent.is_constant() || axis.extent.as_int64() <= 0)) {
            return { decision, {}, std::numeric_limits<double>::infinity(), false };
        }
    }
    std::vector<std::size_t> slots;
    std::vector<int64_t>     base_iters;
    if (!CollectBlockAxes(axes, slots, base_iters)) {
        return SolvedSchedule{
            decision, {}, std::numeric_limits<double>::infinity(), false
        };  // cannot decide — traffic is not statically known
    }
    if (slots.empty()) {
        // Element axes retain their declared relative order. Their one legal
        // identity schedule (including a whole call with no axes) is still
        // fully priced, even when its fixed workspace does not fit.
        const auto traffic = EvaluateLoopScheduleTraffic(problem, decision);
        return { decision, traffic, CostOfTraffic(traffic, cost_model),
                 FitsInSharedMem(footprints, {}, shared_mem_size) };
    }
    const std::size_t nb = slots.size();

    // Macro-step search bounds: each block axis walks 1..max_scale (clamped so
    // the block never exceeds the axis extent).
    std::vector<int64_t> max_scale(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        const LoopAxis & ax = axes[slots[b]];
        int64_t         hi  = ax.max_scale > 0 ? ax.max_scale : 1;
        if (ax.extent.is_constant()) {
            const int64_t extent = ax.extent.as_int64();
            if (extent > 0 && ax.block > 0) {
                hi = std::min<int64_t>(hi, (extent + ax.block - 1) / ax.block);
            }
        }
        max_scale[b] = std::max<int64_t>(1, hi);
    }

    // Compile the same prefix-sum capacity predicate into affine bounds. Any
    // signed growth or unsafe arithmetic disables this optimization; the leaf
    // predicate below remains the authority for every candidate.
    struct CapacityPrefix {
        int64_t base{ 0 };
        std::vector<int64_t> growth;
    };
    std::vector<CapacityPrefix> capacity_prefixes;
    CapacityPrefix prefix{ 0, std::vector<int64_t>(nb, 0) };
    bool bounded = shared_mem_size <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max());
    for (const auto & fp : footprints) {
        if (!bounded || __builtin_add_overflow(prefix.base, fp.base_bytes, &prefix.base)) {
            bounded = false;
            break;
        }
        for (std::size_t i = 0; i < fp.scale_axes.size(); ++i) {
            const int64_t growth = i < fp.scale_bytes.size() ? fp.scale_bytes[i] : 0;
            if (growth < 0) {
                bounded = false;
                break;
            }
            for (std::size_t b = 0; b < nb; ++b) {
                if (fp.scale_axes[i]->name == axes[slots[b]].var->name &&
                    __builtin_add_overflow(prefix.growth[b], growth, &prefix.growth[b])) {
                    bounded = false;
                    break;
                }
            }
            if (!bounded) break;
        }
        if (!bounded) break;
        capacity_prefixes.push_back(prefix);
    }
    if (!bounded) capacity_prefixes.clear();
    // Resolve prerequisite names once; an absent block prerequisite has the
    // same no-op meaning as the original leaf check.
    std::vector<std::vector<std::size_t>> prerequisites(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        if (!axes[slots[b]].requires_full.defined()) continue;
        for (std::size_t p = 0; p < nb; ++p) {
            if (axes[slots[p]].var->name == axes[slots[b]].requires_full->name) {
                prerequisites[b].push_back(p);
            }
        }
    }

    // Legal axis orders (BFS over the swap graph, element axes keep their order).
    const auto orders = EnumerateLegalOrders(calls, axes);

    std::vector<int64_t>        scales(nb, 1);
    std::vector<int64_t>        best_scales(nb, 1);
    std::vector<std::size_t>    best_order(axes.size());
    std::iota(best_order.begin(), best_order.end(), 0);
    LoopScheduleTraffic         best_traffic;
    double                      best_cost        = std::numeric_limits<double>::infinity();
    int64_t                     best_outer_score = std::numeric_limits<int64_t>::max();
    bool                        found            = false;

    std::size_t scored_combinations = 0;
    std::size_t dependency_pruned = 0;
    std::size_t capacity_pruned = 0;
    auto capacity_limit = [&](std::size_t b, int64_t upper) {
        const int64_t original = upper;
        for (const auto & bound : capacity_prefixes) {
            int64_t base = bound.base;
            for (std::size_t i = 0; i < b; ++i) {
                int64_t extra;
                if (__builtin_mul_overflow(bound.growth[i], scales[i] - 1, &extra) ||
                    __builtin_add_overflow(base, extra, &base)) return original;
            }
            // Remaining axes at scale 1 form a lower bound, even when a
            // dependency will later force one of them to its full extent.
            if (base > static_cast<int64_t>(shared_mem_size)) return int64_t{ 0 };
            if (bound.growth[b] == 0) continue;
            int64_t remaining;
            if (__builtin_sub_overflow(static_cast<int64_t>(shared_mem_size), base, &remaining)) return original;
            const int64_t extra = remaining / bound.growth[b];
            if (extra < upper - 1) upper = extra + 1;
        }
        return upper;
    };

    std::function<void(std::size_t)> search_scales = [&](std::size_t b) {
        if (b == nb) {
            ++scored_combinations;
            std::unordered_map<std::string, int64_t> scale_by_name;
            for (std::size_t i = 0; i < nb; ++i) {
                scale_by_name[axes[slots[i]].var->name] = scales[i];
            }
            // Capacity 0 means "nothing fits", NOT "unlimited": the caller
            // derived an empty budget (e.g. tcm - A - C clamped at 0), and
            // every macro step — the base one included — is over budget. The
            // solve then finds no candidate and the caller falls back to the
            // default order / base block, instead of silently re-solving with
            // no capacity constraint at all.
            if (!FitsInSharedMem(footprints, scale_by_name, shared_mem_size)) {
                return;
            }
            // Iteration counts under the chosen macro steps.
            std::vector<int64_t> iters(nb);
            for (std::size_t i = 0; i < nb; ++i) {
                const LoopAxis & ax    = axes[slots[i]];
                const int64_t   block = ax.block * scales[i];
                const int64_t   ext   = ax.extent.as_int64();
                iters[i]              = (ext + block - 1) / block;
            }
            std::unordered_map<std::string, int64_t> iter_by_name;
            for (std::size_t i = 0; i < nb; ++i) {
                scale_by_name[axes[slots[i]].var->name] = scales[i];
                iter_by_name[axes[slots[i]].var->name]  = iters[i];
            }
            for (const auto & order : orders) {
                std::vector<LoopAxis> ordered;
                ordered.reserve(axes.size());
                for (std::size_t idx : order) {
                    ordered.push_back(axes[idx]);
                }
                const LoopScheduleTraffic traffic =
                    TrafficOfOrder(calls, ordered, footprints, scale_by_name, iter_by_name);
                const double  cost        = CostOfTraffic(traffic, cost_model);
                const int64_t outer_score = BlockOuterScore(ordered);
                if (cost < best_cost || (cost == best_cost && outer_score < best_outer_score)) {
                    best_cost        = cost;
                    best_outer_score = outer_score;
                    best_traffic     = traffic;
                    best_order       = order;
                    best_scales      = scales;
                    found            = true;
                }
            }
            return;
        }
        int64_t lower = 1;
        int64_t upper = max_scale[b];
        for (const auto p : prerequisites[b]) {
            if (p < b && scales[p] < max_scale[p]) upper = 1;
        }
        // The dependent may precede its prerequisite (H before W). Force the
        // future prerequisite here rather than generating and rejecting leaves.
        for (std::size_t i = 0; i < b; ++i) {
            if (scales[i] <= 1) continue;
            if (std::find(prerequisites[i].begin(), prerequisites[i].end(), b) != prerequisites[i].end()) {
                lower = max_scale[b];
            }
        }
        // A self-prerequisite permits only scale 1 and full. Keep their original
        // order while omitting the impossible interior values.
        const bool requires_self =
            std::find(prerequisites[b].begin(), prerequisites[b].end(), b) != prerequisites[b].end();
        const int64_t dependent_upper = upper;
        upper = capacity_limit(b, upper);
        const int64_t dependency_choices = std::max<int64_t>(0, dependent_upper - lower + 1);
        const int64_t capacity_choices = std::max<int64_t>(0, upper - lower + 1);
        dependency_pruned += static_cast<std::size_t>(max_scale[b] - dependency_choices);
        capacity_pruned += static_cast<std::size_t>(dependency_choices - capacity_choices);
        for (int64_t s = lower; s <= upper; ++s) {
            if (requires_self && s > 1 && s < max_scale[b]) {
                ++dependency_pruned;
                continue;
            }
            scales[b] = s;
            search_scales(b + 1);
        }
    };
    search_scales(0);
    VLOG(3) << "loop_schedule_search combinations=" << scored_combinations
            << " dependency_pruned=" << dependency_pruned << " capacity_pruned=" << capacity_pruned;

    if (!found) {
        const auto traffic = EvaluateLoopScheduleTraffic(problem, decision);
        return SolvedSchedule{ decision, traffic, CostOfTraffic(traffic, cost_model), false };
    }

    // Emit steps only when some macro step differs from the base block; emit
    // axis_order only when the best order is non-identity.
    bool any_scaled = false;
    for (std::size_t b = 0; b < nb; ++b) {
        if (best_scales[b] != 1) {
            any_scaled = true;
            break;
        }
    }
    if (any_scaled) {
        decision.steps.reserve(nb);
        for (std::size_t b = 0; b < nb; ++b) {
            decision.steps.push_back({ axes[slots[b]].var, axes[slots[b]].block * best_scales[b] });
        }
    }

    bool is_identity = true;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        if (best_order[i] != i) {
            is_identity = false;
            break;
        }
    }
    if (!is_identity) {
        decision.axis_order.reserve(axes.size());
        for (std::size_t idx : best_order) {
            decision.axis_order.push_back(axes[idx].var);
        }
    }
    return SolvedSchedule{ decision, best_traffic, best_cost, true };
}

SelectedLoopSchedule SolveLoopScheduleCandidates(const std::vector<LoopScheduleProblem> & problems,
                                                 std::size_t                              shared_mem_size,
                                                 const LoopScheduleCostModel &            cost_model) {
    PADDLE_ENFORCE_EQ(!problems.empty(), true,
                      ::common::errors::InvalidArgument("loop scheduling requires a primary problem"));
    SelectedLoopSchedule selected{ 0, SolveLoopScheduleScored(problems.front(), shared_mem_size, cost_model) };
    for (std::size_t i = 1; i < problems.size(); ++i) {
        auto result = SolveLoopScheduleScored(problems[i], shared_mem_size, cost_model);
        if (result.solved && (!selected.result.solved || result.cost < selected.result.cost)) {
            selected = { i, std::move(result) };
        }
    }
    return selected;
}

ir::stmt::BlockRef ApplyLoopSchedule(const std::vector<SpeCallDecl> &         calls,
                                     const std::vector<LoopAxis> &            axes,
                                     const LoopScheduleDecision &             decision) {
    const std::size_t k = axes.size();
    std::vector<SpeCallDecl> scheduled_calls = calls;

    // Resolve the full axis order. Empty `axis_order` keeps the declaration
    // order; otherwise it must be a complete permutation of every axis (element
    // and block), applied by name.
    std::vector<LoopAxis> ordered = axes;
    if (!decision.axis_order.empty()) {
        PADDLE_ENFORCE_EQ(decision.axis_order.size(), axes.size(),
                          ::common::errors::InvalidArgument(
                              "loop-schedule axis_order size {} does not match {} axes",
                              decision.axis_order.size(), axes.size()));
        std::vector<LoopAxis> reordered;
        reordered.reserve(axes.size());
        for (const ir::Var & v : decision.axis_order) {
            const auto it = std::find_if(axes.begin(), axes.end(), [&](const LoopAxis & a) {
                return a.var->name == v->name;
            });
            PADDLE_ENFORCE_NE(it, axes.end(), ::common::errors::InvalidArgument(
                                                 "loop-schedule axis_order references an unknown axis"));
            reordered.push_back(*it);
        }
        ordered = std::move(reordered);
    }

    // Apply the solved macro steps: the apply side hands the BASE-block axes (its
    // scratch shapes and call args already used the solved M/N tiles); overwrite
    // each block axis's `block` with its solved step so the emitted For strides
    // match. Empty `steps` keeps every block axis at its base block.
    for (LoopAxis & ax : ordered) {
        if (ax.block > 0) {
            for (const AxisStep & step : decision.steps) {
                if (step.axis->name == ax.var->name) {
                    ax.block = step.value;
                    break;
                }
            }
        }
    }

    // Placement rule: a call lives in the innermost loop axis its indices depend
    // on; no loop deps means the call sits above every loop (executed once).
    std::vector<int> placement(calls.size(), -1);
    for (std::size_t c = 0; c < scheduled_calls.size(); ++c) {
        // The declared deps are the single source of truth: a call whose RUNTIME
        // addressing references a loop axis the declarer did NOT declare is a
        // desynchronization between the declared facts and the attached call
        // (the apply side would silently widen the placement and execute it far
        // more often than the cost model priced). Fail loud instead.
        for (const ir::Var & v : CollectRuntimeDeps(scheduled_calls[c], ordered)) {
            PADDLE_ENFORCE_EQ(
                DependsOn(scheduled_calls[c].loop_deps, v), true,
                ::common::errors::InvalidArgument(
                    "loop-schedule call '%s' addresses loop axis '%s' at runtime but does not declare it in loop_deps",
                    scheduled_calls[c].id, v->name));
        }
        for (const ir::Var & v : scheduled_calls[c].loop_deps) {
            int idx = -1;
            for (std::size_t i = 0; i < ordered.size(); ++i) {
                if (ordered[i].var->name == v->name) {
                    idx = static_cast<int>(i);
                    break;
                }
            }
            PADDLE_ENFORCE_NE(idx, -1, ::common::errors::InvalidArgument(
                                           "loop-schedule loop_deps references an unknown axis"));
            placement[c] = std::max(placement[c], idx);
        }
    }

    // Group calls by placement layer.
    std::vector<std::vector<ir::stmt::StmtRef>> layer_stmts(k);
    std::vector<ir::stmt::StmtRef>              outermost;
    for (std::size_t c = 0; c < scheduled_calls.size(); ++c) {
        PADDLE_ENFORCE_EQ(scheduled_calls[c].call.defined() || !scheduled_calls[c].lowered_stmts.empty(), true,
                          ::common::errors::InvalidArgument("loop-schedule call '" + scheduled_calls[c].id +
                                                            "' (index " + std::to_string(c) + ") is undefined"));
        auto statements = scheduled_calls[c].lowered_stmts;
        if (statements.empty()) {
            statements.push_back(ir::stmt::Evaluate(scheduled_calls[c].call));
        }
        auto & destination = placement[c] < 0 ? outermost : layer_stmts[static_cast<std::size_t>(placement[c])];
        destination.insert(destination.end(), statements.begin(), statements.end());
    }

    // Build the nest innermost-first. The innermost non-empty layer seeds the
    // body; each outer layer then wraps the inner nest in that axis's For and
    // prepends its own calls.
    int innermost = static_cast<int>(k) - 1;
    while (innermost >= 0 && layer_stmts[static_cast<std::size_t>(innermost)].empty()) {
        --innermost;
    }

    ir::stmt::BlockRef body = ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
    // Logical window beginnings already occur in the call arguments. Loop
    // variables remain nonnegative ordinals, including for halo producers.
    const auto axis_ub = [](const LoopAxis & ax) -> ir::Expr {
        // Step one is the extent itself, matching its ordinal declaration
        // without relying on generic IR simplification of (extent + 0) / 1.
        const ir::Expr span = ax.block > 1 ? CeilDivExpr(ax.extent, ax.block) : ax.extent;
        return span;
    };
    if (innermost >= 0) {
        body = ir::stmt::BlockRef(layer_stmts[static_cast<std::size_t>(innermost)]);
        for (int j = innermost - 1; j >= 0; --j) {
            const LoopAxis & inner = ordered[static_cast<std::size_t>(j + 1)];
            std::vector<ir::stmt::StmtRef> stmts = layer_stmts[static_cast<std::size_t>(j)];
            stmts.push_back(ir::stmt::For(inner.var, ir::Expr(int64_t(0)), axis_ub(inner), ir::ForType::Serial,
                                          ir::DeviceAPI::Host, body));
            body = ir::stmt::BlockRef(std::move(stmts));
        }
        const LoopAxis & outer = ordered[0];
        body = ir::stmt::BlockRef({ ir::stmt::For(outer.var, ir::Expr(int64_t(0)), axis_ub(outer), ir::ForType::Serial,
                                                  ir::DeviceAPI::Host, body) });
    }

    // Calls with no loop deps sit above every loop.
    if (!outermost.empty()) {
        std::vector<ir::stmt::StmtRef> stmts = std::move(outermost);
        for (const ir::stmt::StmtRef & s : body->stmts()) {
            stmts.push_back(s);
        }
        body = ir::stmt::BlockRef(std::move(stmts));
    }
    return body;
}

}  // namespace cinn::hlir::spe
