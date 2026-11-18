// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_group_window_plan.h"

#include <algorithm>
#include <limits>
#include <ostream>
#include <unordered_set>
#include <utility>

#include "paddle/cinn/common/ir_util.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {
namespace {

// A static upper window in a single moving tensor frame. The frame refers to
// a canonical output axis; begin/size are constants relative to that frame.
// Keeping this bounded representation rejects mixed-stride fan-out before a
// min/max expression could conceal an unpriced tile-dependent capacity.
struct AxisWindow {
    int64_t group_axis{ -1 };
    int64_t scale{ 0 };
    int64_t begin{ 0 };
    int64_t size{ 0 };
};
using StaticWindow = std::vector<AxisWindow>;

struct ValueWindowFrame {
    std::vector<int64_t> logical_shape;
    StaticWindow nominal;
    StaticWindow materialized;
    std::vector<int64_t> capacity_shape;
    std::vector<size_t> clipped_iteration_axes;
    bool boundary{ false };
    bool owned{ false };
};

// The sole ownership/capacity/access analysis. Both public projections below
// consume these immutable static facts; neither repeats affine propagation.
struct GroupWindowFrames {
    std::vector<::pir::Operation *> operations;
    std::unordered_map<::pir::Value, ValueWindowFrame> values;
    std::unordered_map<::pir::Value, StaticWindow> boundary_inputs;
    std::unordered_map<const ::pir::Operation *, OpTileAccess> accesses;
    OperationTilePlan canonical;
    int64_t tile_count{ 0 };
};

int64_t CheckedAdd(int64_t a, int64_t b) {
    PADDLE_ENFORCE_EQ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
                          (b < 0 && a < std::numeric_limits<int64_t>::min() - b), false,
                      ::common::errors::InvalidArgument("UnboundedTileCapacity: window addition overflows"));
    return a + b;
}

int64_t CheckedSubtract(int64_t a, int64_t b) {
    int64_t difference;
    PADDLE_ENFORCE_EQ(__builtin_sub_overflow(a, b, &difference), false,
                      ::common::errors::InvalidArgument("UnboundedTileCapacity: window subtraction overflows"));
    return difference;
}

int64_t CheckedMultiply(int64_t a, int64_t b) {
    PADDLE_ENFORCE_GE(a, 0, ::common::errors::InvalidArgument("window scale must be nonnegative"));
    PADDLE_ENFORCE_GE(b, 0, ::common::errors::InvalidArgument("window scale must be nonnegative"));
    PADDLE_ENFORCE_EQ(a != 0 && b > std::numeric_limits<int64_t>::max() / a, false,
                      ::common::errors::InvalidArgument("UnboundedTileCapacity: window scale overflows"));
    return a * b;
}

TensorRegion EmptyRegion(size_t rank) {
    TensorRegion result;
    result.axes.assign(rank, { ir::Expr(int64_t(0)), ir::Expr(int64_t(0)) });
    result.empty = ir::Expr(true);
    return result;
}

const std::vector<int64_t> & FullShape(const LogicalShapeTable & shapes, ::pir::Value value) {
    const auto found = shapes.find(value);
    PADDLE_ENFORCE_NE(found, shapes.end(),
                      ::common::errors::InvalidArgument("MissingLogicalShape: group window value has no logical shape"));
    for (const auto extent : found->second) {
        PADDLE_ENFORCE_GT(extent, 0,
                          ::common::errors::InvalidArgument("group windows require positive static logical dimensions"));
    }
    return found->second;
}

bool TiledAxis(const OperationTilePlan & plan, size_t axis) {
    return std::any_of(plan.tile_axes.begin(), plan.tile_axes.end(),
                       [axis](const auto & tiled) { return tiled.output_axis == axis; });
}

TensorRegion ConstantRegion(const StaticWindow & window) {
    TensorRegion region;
    for (const auto & axis : window) {
        region.axes.push_back({ ir::Expr(axis.begin), ir::Expr(axis.size) });
    }
    return region;
}

StaticWindow MapWindow(const OperandAccess & access, const StaticWindow & output,
                       const std::vector<int64_t> & full_shape) {
    const auto request = RequiredInputRegion(access, ConstantRegion(output), full_shape);
    StaticWindow result;
    for (size_t axis = 0; axis < request.axes.size(); ++axis) {
        const auto & mapping = access.input_axes.at(axis);
        AxisWindow mapped;
        if (mapping.kind == AxisAccessKind::kMapped) {
            const auto & source = output.at(static_cast<size_t>(mapping.output_axis));
            mapped.group_axis = source.group_axis;
            mapped.scale = CheckedMultiply(source.scale, mapping.scale);
        }
        mapped.begin = SimplifyTileExpr(request.axes[axis].begin).as_int64();
        mapped.size = SimplifyTileExpr(request.axes[axis].size).as_int64();
        CheckedAdd(mapped.begin, mapped.size);
        result.push_back(mapped);
    }
    return result;
}

StaticWindow CoverWindows(const StaticWindow & a, const StaticWindow & b) {
    PADDLE_ENFORCE_EQ(a.size(), b.size(), ::common::errors::InvalidArgument("group window cover rank mismatch"));
    StaticWindow result = a;
    for (size_t axis = 0; axis < a.size(); ++axis) {
        if (a[axis].group_axis != b[axis].group_axis || a[axis].scale != b[axis].scale) {
            throw WindowPlanRejection(WindowPlanRejectReason::kConflictingMovingFrame,
                                      "consumers have conflicting moving frames on input axis " + std::to_string(axis));
        }
        const int64_t end = std::max(CheckedAdd(a[axis].begin, a[axis].size),
                                     CheckedAdd(b[axis].begin, b[axis].size));
        result[axis].begin = std::min(a[axis].begin, b[axis].begin);
        result[axis].size = CheckedSubtract(end, result[axis].begin);
    }
    return result;
}

StaticWindow CoverInputWindows(const StaticWindow & a, const StaticWindow & b,
                               const std::vector<int64_t> & shape) {
    PADDLE_ENFORCE_EQ(a.size(), b.size(), ::common::errors::InvalidArgument("input window rank mismatch"));
    StaticWindow result;
    for (size_t axis = 0; axis < a.size(); ++axis) {
        const auto full = [&](const AxisWindow & window) {
            return window.scale == 0 && window.begin <= 0 && CheckedAdd(window.begin, window.size) >= shape[axis];
        };
        if (full(a[axis]) || full(b[axis])) {
            // A whole-image read subsumes every semantic-valid tiled read,
            // including SE's independent global-reduction and gate accesses.
            result.push_back({ -1, 0, 0, shape[axis] });
        } else {
            result.push_back(CoverWindows({ a[axis] }, { b[axis] }).front());
        }
    }
    return result;
}

bool ContainsStatic(const StaticWindow & storage, const StaticWindow & request,
                    const std::vector<int64_t> & shape) {
    if (storage.size() != request.size()) return false;
    for (size_t axis = 0; axis < storage.size(); ++axis) {
        const auto & outer = storage[axis];
        const auto & inner = request[axis];
        if (outer.scale == 0 && outer.begin <= 0 && CheckedAdd(outer.begin, outer.size) >= shape[axis]) continue;
        if (outer.group_axis != inner.group_axis || outer.scale != inner.scale || outer.begin > inner.begin ||
            CheckedAdd(outer.begin, outer.size) < CheckedAdd(inner.begin, inner.size)) return false;
    }
    return true;
}

StaticWindow NominalWindow(const OperationTilePlan & plan, const std::vector<int64_t> & shape) {
    const auto nominal = BuildNominalTileShape(plan);
    StaticWindow result;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        const bool moving = TiledAxis(plan, axis);
        result.push_back({ moving ? static_cast<int64_t>(axis) : -1, moving ? 1 : 0, 0,
                           moving ? nominal.at(axis) : shape[axis] });
    }
    return result;
}

StaticWindow Materialize(const StaticWindow & request, const OperationTilePlan & plan,
                         const std::vector<int64_t> & full_shape, bool materialize_halo) {
    const auto nominal = BuildNominalTileShape(plan);
    PADDLE_ENFORCE_EQ(request.size(), full_shape.size(),
                      ::common::errors::InvalidArgument("group materialization rank mismatch"));
    StaticWindow result = request;
    for (size_t axis = 0; axis < request.size(); ++axis) {
        if (!TiledAxis(plan, axis)) {
            // Untiled axes keep their own complete logical domain. Image-edge
            // padding is interpreted by the reader, never allocated as halo.
            result[axis] = { -1, 0, 0, full_shape[axis] };
            continue;
        }
        if (!materialize_halo) {
            result[axis].begin = 0;
            result[axis].size = nominal.at(axis);
            continue;
        }
        const int64_t end = std::max(nominal.at(axis), CheckedAdd(request[axis].begin, request[axis].size));
        result[axis].begin = std::min(int64_t(0), request[axis].begin);
        result[axis].size = CheckedSubtract(end, result[axis].begin);
    }
    return result;
}

TensorRegion SymbolicRegion(const StaticWindow & window, const std::vector<ir::Expr> & origins,
                            const ir::Expr & inactive) {
    TensorRegion region;
    region.empty = inactive;
    for (const auto & axis : window) {
        ir::Expr begin(axis.begin);
        if (axis.scale != 0) {
            begin = SimplifyTileExpr(ir::Add::Make(
                ir::Mul::Make(origins.at(static_cast<size_t>(axis.group_axis)), ir::Expr(axis.scale)), begin));
        }
        region.axes.push_back({ begin, ir::Expr(axis.size) });
    }
    return region;
}

ir::Expr Evaluate(const ir::Expr & expression, const ir::Var & tile, int64_t index) {
    auto result = ir::ir_utils::IRCopy(expression);
    common::Substitute(&result, { { tile.get(), ir::Expr(index) } });
    result = SimplifyTileExpr(result);
    PADDLE_ENFORCE_EQ(result.is_constant(), true,
                      ::common::errors::InvalidArgument("group window is not evaluable in its frozen tile grid"));
    return result;
}

struct EvaluatedRegion {
    std::vector<int64_t> begin;
    std::vector<int64_t> size;
    bool empty{ false };
};

template <typename EvaluateExpr>
EvaluatedRegion ReadRegion(const TensorRegion & region, EvaluateExpr evaluate) {
    EvaluatedRegion result;
    result.empty = evaluate(region.empty).as_bool();
    for (const auto & axis : region.axes) {
        const int64_t begin = evaluate(axis.begin).as_int64();
        const int64_t size = evaluate(axis.size).as_int64();
        PADDLE_ENFORCE_GE(size, 0,
                          ::common::errors::InvalidArgument("group window has a negative interval size"));
        CheckedAdd(begin, size);
        result.begin.push_back(begin);
        result.size.push_back(size);
        result.empty |= size == 0;
    }
    return result;
}

EvaluatedRegion Evaluate(const TensorRegion & region, const ir::Var & tile, int64_t index) {
    return ReadRegion(region, [&](const ir::Expr & expression) { return Evaluate(expression, tile, index); });
}

EvaluatedRegion ReadConstantRegion(const TensorRegion & region) {
    return ReadRegion(region, [](const ir::Expr & expression) {
        const auto value = SimplifyTileExpr(expression);
        PADDLE_ENFORCE_EQ(value.is_constant(), true,
                          ::common::errors::InvalidArgument("constant window footprint contains a symbolic coordinate"));
        return value;
    });
}

bool Contains(const EvaluatedRegion & outer, const EvaluatedRegion & inner) {
    if (inner.empty) return true;
    if (outer.empty || outer.begin.size() != inner.begin.size()) return false;
    for (size_t axis = 0; axis < outer.begin.size(); ++axis) {
        if (outer.begin[axis] > inner.begin[axis] ||
            CheckedAdd(outer.begin[axis], outer.size[axis]) < CheckedAdd(inner.begin[axis], inner.size[axis])) return false;
    }
    return true;
}

}  // namespace

WindowPlanRejection::WindowPlanRejection(WindowPlanRejectReason reason, const std::string & detail)
    : std::invalid_argument(
          std::string(reason == WindowPlanRejectReason::kConflictingMovingFrame ? "ConflictingMovingFrame: " :
                      reason == WindowPlanRejectReason::kConflictingOwnedDomain ? "ConflictingOwnedDomain: " :
                      reason == WindowPlanRejectReason::kIncompatibleTileOwnership ? "IncompatibleTileOwnership: " :
                      "InsufficientDefinedRegion: ") + detail), reason_(reason) {}

TensorRegion InstantiateTileRegion(const TensorRegion & region, const ir::Var & formal_tile_id,
                                   const ir::Expr & actual_tile_id) {
    auto instantiate = [&](const ir::Expr & expression) {
        auto result = ir::ir_utils::IRCopy(expression);
        common::Substitute(&result, { { formal_tile_id.get(), actual_tile_id } });
        return SimplifyTileExpr(result);
    };
    TensorRegion result;
    result.empty = instantiate(region.empty);
    for (const auto & axis : region.axes) result.axes.push_back({ instantiate(axis.begin), instantiate(axis.size) });
    return result;
}

namespace {

GroupWindowFrames AnalyzeGroupFrames(
    const std::vector<::pir::Operation *> & topological_ops,
    const LogicalShapeTable & full_shapes,
    const std::unordered_map<const ::pir::Operation *, OperationTilePlan> & plans,
    const std::vector<::pir::Value> & escaping_outputs,
    const WindowPlanOptions & options) {
    PADDLE_ENFORCE_GT(topological_ops.size(), 0UL,
                      ::common::errors::InvalidArgument("group window analysis requires operations"));
    PADDLE_ENFORCE_GT(escaping_outputs.size(), 0UL,
                      ::common::errors::InvalidArgument("group window analysis requires an escaping output"));
    GroupWindowFrames result;
    result.operations = topological_ops;
    const std::unordered_set<::pir::Operation *> members(topological_ops.begin(), topological_ops.end());
    const std::unordered_set<::pir::Value> escaping(escaping_outputs.begin(), escaping_outputs.end());
    const auto canonical_it = plans.find(escaping_outputs.front().defining_op());
    PADDLE_ENFORCE_NE(canonical_it, plans.end(),
                      ::common::errors::InvalidArgument("group window canonical output has no frozen plan"));
    const auto & canonical = canonical_it->second;
    const bool atomic = topological_ops.size() == 1 &&
                        GetSpmdParallelInterface(pir::CompatibleInfo::OpName(*topological_ops.front()))->RequiresAtomicExecutionWhenStandalone();
    PADDLE_ENFORCE_EQ(!atomic || canonical.tile_count == 1, true,
                      ::common::errors::InvalidArgument("atomic window plans must be untiled"));
    result.tile_count = canonical.tile_count;
    result.canonical = canonical;
    std::unordered_map<::pir::Value, StaticWindow> windows;
    std::unordered_map<::pir::Value, StaticWindow> demands;
    auto & accesses = result.accesses;
    std::unordered_map<const ::pir::Operation *, std::vector<StaticWindow>> static_reads;
    std::unordered_set<::pir::Operation *> visited;
    auto ensure_value = [&](::pir::Value value) -> ValueWindowFrame & {
        const auto [it, inserted] = result.values.emplace(value, ValueWindowFrame{});
        if (inserted) {
            it->second.logical_shape = FullShape(full_shapes, value);
        }
        return it->second;
    };
    for (auto * op : topological_ops) {
        PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("group window operation is null"));
        const auto plan = plans.find(op);
        PADDLE_ENFORCE_NE(plan, plans.end(),
                          ::common::errors::InvalidArgument("group window operation has no frozen tile plan"));
        for (const auto operand : op->operands_source()) {
            if (!operand) continue;
            if (members.count(operand.defining_op())) {
                PADDLE_ENFORCE_EQ(visited.count(operand.defining_op()), 1UL,
                                  ::common::errors::InvalidArgument("group window operations must be topologically ordered"));
            }
        }
        const auto * iface = GetSpmdParallelInterface(pir::CompatibleInfo::OpName(*op));
        for (const auto axis : iface->FullOutputAxes(*op)) {
            PADDLE_ENFORCE_EQ(axis >= 0 && static_cast<size_t>(axis) < plan->second.output_shape.size(), true,
                              ::common::errors::InvalidArgument("full output axis is out of range"));
            if (TiledAxis(plan->second, static_cast<size_t>(axis))) {
                throw WindowPlanRejection(WindowPlanRejectReason::kIncompatibleTileOwnership,
                                          "frozen plan partitions a required full output axis");
            }
        }
        auto description = iface->DescribeTileAccess(*op, full_shapes);
        PADDLE_ENFORCE_EQ(description.legacy, false,
                          ::common::errors::InvalidArgument("UnregisteredTileAccess: op '%s' requires legacy geometry: %s",
                                                            op->name(), description.legacy_reason));
        accesses.emplace(op, std::move(description));
        for (const auto value : op->results()) {
            auto & value_plan = ensure_value(value);
            if (!escaping.count(value) && !atomic) continue;
            const auto & own_plan = plan->second;
            bool compatible = own_plan.tile_count == result.tile_count &&
                              own_plan.parallel_grid == canonical.parallel_grid &&
                              own_plan.parallel_loop_size == canonical.parallel_loop_size &&
                              own_plan.tile_axes.size() == canonical.tile_axes.size();
            for (size_t axis = 0; compatible && axis < canonical.tile_axes.size(); ++axis) {
                const auto & a = canonical.tile_axes[axis];
                const auto & b = own_plan.tile_axes[axis];
                compatible = a.output_axis == b.output_axis && a.full_extent == b.full_extent &&
                             a.nominal_tile == b.nominal_tile && a.tile_count == b.tile_count;
            }
            if (!compatible) {
                throw WindowPlanRejection(WindowPlanRejectReason::kConflictingOwnedDomain,
                                          "escaping output frozen grids differ");
            }
            windows.emplace(value, NominalWindow(own_plan, value_plan.logical_shape));
        }
        visited.insert(op);
    }

    // Validate access slots before the plan-only ownership rejection. Both
    // projections share this check before any reverse window propagation.
    for (auto * consumer : topological_ops) {
        for (const auto & access : accesses.at(consumer).tensor_reads) {
            PADDLE_ENFORCE_LT(access.operand_index, consumer->num_operands(),
                              ::common::errors::InvalidArgument("tile access operand slot is out of range"));
            PADDLE_ENFORCE_LT(access.output_index, consumer->num_results(),
                              ::common::errors::InvalidArgument("tile access output index is out of range"));
            const auto value = consumer->operand_source(access.operand_index);
            PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                              ::common::errors::InvalidArgument("tile access describes an absent operand slot"));
            auto * producer = value.defining_op();
            if (!members.count(producer)) continue;
            const auto & producer_plan = plans.at(producer);
            const auto & consumer_plan = plans.at(consumer);
            if (!atomic && (producer_plan.tile_count != consumer_plan.tile_count ||
                            producer_plan.parallel_grid != consumer_plan.parallel_grid ||
                            producer_plan.output_shape.size() != consumer_plan.output_shape.size())) {
                throw WindowPlanRejection(WindowPlanRejectReason::kIncompatibleTileOwnership,
                                          "internal frozen worker grids differ");
            }
        }
    }

    // One reverse traversal: every consumer has chosen its complete execution
    // window before propagating it. A wider nominal cover therefore reaches
    // all upstream producers, including chained stride and halo consumers.
    for (auto op_it = topological_ops.rbegin(); op_it != topological_ops.rend(); ++op_it) {
        auto * op = *op_it;
        for (const auto value : op->results()) {
            if (escaping.count(value) || atomic) continue;
            const auto demand = demands.find(value);
            PADDLE_ENFORCE_NE(demand, demands.end(),
                              ::common::errors::InvalidArgument("group result has no path to an escaping output"));
            windows[value] = Materialize(demand->second, plans.at(op), FullShape(full_shapes, value),
                                         options.materialize_halo);
        }
        for (const auto & access : accesses.at(op).tensor_reads) {
            const auto input = op->operand_source(access.operand_index);
            ensure_value(input);
            const auto incoming = MapWindow(access, windows.at(op->result(access.output_index)), FullShape(full_shapes, input));
            static_reads[op].push_back(incoming);
            const auto [it, inserted] = demands.emplace(input, incoming);
            if (!inserted) {
                it->second = members.count(input.defining_op())
                                 ? CoverWindows(it->second, incoming)
                                 : CoverInputWindows(it->second, incoming, FullShape(full_shapes, input));
            }
        }
    }

    // Affine frame containment proves every active tile at once. A complete
    // stationary logical axis contains every image-valid request; otherwise
    // relative endpoints must be contained in the same moving frame.
    for (auto * consumer : topological_ops) {
        const auto & reads = accesses.at(consumer).tensor_reads;
        for (size_t i = 0; i < reads.size(); ++i) {
            const auto value = consumer->operand_source(reads[i].operand_index);
            auto * producer = value.defining_op();
            if (!members.count(producer)) continue;
            const auto & producer_plan = plans.at(producer);
            const auto & consumer_plan = plans.at(consumer);
            // Preserve the existing fusion eligibility: the consumer's
            // nominal read must cover the producer nominal core. Only spatial
            // axes may overproduce a halo; a full-channel reduction is a cut.
            if (!atomic) {
                const auto producer_nominal = BuildNominalTileShape(producer_plan);
                const auto consumer_nominal = NominalWindow(consumer_plan,
                    FullShape(full_shapes, consumer->result(reads[i].output_index)));
                const auto nominal_read = MapWindow(reads[i], consumer_nominal, FullShape(full_shapes, value));
                for (size_t axis = 0; axis < nominal_read.size(); ++axis) {
                    if (nominal_read[axis].begin > 0 ||
                        CheckedAdd(nominal_read[axis].begin, nominal_read[axis].size) < producer_nominal.at(axis)) {
                        throw WindowPlanRejection(WindowPlanRejectReason::kIncompatibleTileOwnership,
                                                  "consumer nominal read does not contain the producer core");
                    }
                    if (options.axis_roles && TiledAxis(producer_plan, axis) &&
                        options.axis_roles->at(producer).at(axis) != ::paddle::dialect::AxisRole::kSpatial &&
                        (nominal_read[axis].begin != 0 || nominal_read[axis].size != producer_nominal.at(axis))) {
                        throw WindowPlanRejection(WindowPlanRejectReason::kIncompatibleTileOwnership,
                                                  "nonspatial producer tiles cannot supply a halo");
                    }
                }
            }
            if ((options.materialize_halo || escaping.count(value)) &&
                !ContainsStatic(windows.at(value), static_reads.at(consumer).at(i), FullShape(full_shapes, value))) {
                throw WindowPlanRejection(WindowPlanRejectReason::kInsufficientDefinedRegion,
                                          "consumer reads beyond the producer's worker-owned window");
            }
        }
    }

    for (auto & [value, frame] : result.values) {
        const auto window = windows.find(value);
        if (window == windows.end()) {
            frame.boundary = true;
            for (const auto extent : frame.logical_shape) {
                frame.materialized.push_back({ -1, 0, 0, extent });
            }
            frame.nominal = frame.materialized;
            frame.capacity_shape = frame.logical_shape;
            const auto demand = demands.find(value);
            if (demand != demands.end()) result.boundary_inputs.emplace(value, demand->second);
            continue;
        }
        frame.materialized = window->second;
        frame.nominal = frame.materialized;
        const auto & plan = plans.at(value.defining_op());
        const auto nominal_shape = BuildNominalTileShape(plan);
        for (size_t axis = 0; axis < frame.nominal.size(); ++axis) {
            frame.nominal[axis].begin = 0;
            frame.nominal[axis].size = TiledAxis(plan, axis) ? nominal_shape.at(axis) : frame.logical_shape[axis];
            frame.capacity_shape.push_back(frame.materialized[axis].size);
        }
        frame.owned = escaping.count(value) != 0;
        if (!frame.owned && options.axis_roles) {
            const auto roles = options.axis_roles->find(value.defining_op());
            PADDLE_ENFORCE_NE(roles, options.axis_roles->end(),
                              ::common::errors::InvalidArgument("window execution policy is missing axis roles"));
            PADDLE_ENFORCE_EQ(roles->second.size(), frame.logical_shape.size(),
                              ::common::errors::InvalidArgument("window execution axis-role rank mismatch"));
            for (size_t axis = 0; axis < roles->second.size(); ++axis) {
                if (roles->second[axis] != ::paddle::dialect::AxisRole::kSpatial) {
                    frame.clipped_iteration_axes.push_back(axis);
                }
            }
        }
    }
    return result;
}

TensorRegion MaterializedRegion(const ValueWindowFrame & frame, const std::vector<ir::Expr> & origins,
                                const ir::Expr & inactive) {
    auto region = SymbolicRegion(frame.materialized, origins, frame.boundary ? ir::Expr(false) : inactive);
    return frame.owned ? IntersectRegions(region, LogicalDomain(frame.logical_shape)) : region;
}

TensorRegion IterationRegion(const ValueWindowFrame & frame, const TensorRegion & materialized) {
    if (frame.boundary) return EmptyRegion(frame.logical_shape.size());
    auto iteration = materialized;
    const auto domain = LogicalDomain(frame.logical_shape);
    for (const auto axis : frame.clipped_iteration_axes) {
        iteration.axes[axis] = IntersectIntervals(iteration.axes[axis], domain.axes[axis]);
    }
    return iteration;
}

TensorRegion BoundaryReadRegion(const GroupWindowFrames & frames, ::pir::Value input,
                                const std::vector<ir::Expr> & origins, const ir::Expr & inactive) {
    return IntersectRegions(SymbolicRegion(frames.boundary_inputs.at(input), origins, inactive),
                            LogicalDomain(frames.values.at(input).logical_shape));
}

GroupHalo ProjectHalo(const std::vector<int64_t> & shape, const EvaluatedRegion & nominal,
                      const EvaluatedRegion & materialized) {
    GroupHalo halo;
    if (shape.empty()) {
        // OperationTilePlan retains a synthetic scalar axis only for budget
        // adapters. Logical frames and regions themselves remain rank zero.
        halo.before = { 0 };
        halo.after = { 0 };
    }
    for (size_t axis = 0; axis < nominal.begin.size(); ++axis) {
        halo.before.push_back(std::max(int64_t(0), CheckedSubtract(nominal.begin[axis], materialized.begin[axis])));
        halo.after.push_back(std::max(int64_t(0), CheckedSubtract(CheckedAdd(materialized.begin[axis], materialized.size[axis]),
                                                                    CheckedAdd(nominal.begin[axis], nominal.size[axis]))));
    }
    return halo;
}

}  // namespace

GroupWindowFootprint AnalyzeGroupWindowFootprint(
    const std::vector<::pir::Operation *> & topological_ops,
    const LogicalShapeTable & full_shapes,
    const std::unordered_map<const ::pir::Operation *, OperationTilePlan> & plans,
    const std::vector<::pir::Value> & escaping_outputs,
    const WindowPlanOptions & options) {
    const auto frames = AnalyzeGroupFrames(topological_ops, full_shapes, plans, escaping_outputs, options);
    // These are constant expressions from the authoritative frozen grid. In
    // particular, there is no worker symbol to expand through min/max guards.
    const auto origins = BuildTileOrigins(frames.canonical, BuildTileCoordinates(frames.canonical, ir::Expr(int64_t(0))));
    GroupWindowFootprint result;
    std::unordered_map<::pir::Value, TensorRegion> iterations;
    for (const auto & [value, frame] : frames.values) {
        result.capacity_shapes.emplace(value, frame.capacity_shape);
        const auto materialized = MaterializedRegion(frame, origins, ir::Expr(false));
        iterations.emplace(value, IterationRegion(frame, materialized));
        auto * op = value.defining_op();
        if (!frame.boundary && value == op->result(0)) {
            const auto nominal = SymbolicRegion(frame.nominal, origins, ir::Expr(false));
            result.halos.emplace(op, ProjectHalo(frame.logical_shape, ReadConstantRegion(nominal),
                                                ReadConstantRegion(materialized)));
        }
    }
    for (const auto & [input, demand] : frames.boundary_inputs) {
        const auto read = ReadConstantRegion(BoundaryReadRegion(frames, input, origins, ir::Expr(false)));
        result.boundary_inputs.emplace(input, BoundaryInputFootprint{ read.size, read.begin });
    }
    for (auto * op : frames.operations) {
        auto & footprints = result.operands[op];
        for (const auto & access : frames.accesses.at(op).tensor_reads) {
            const auto input = op->operand_source(access.operand_index);
            const auto request = RequiredInputRegion(access, iterations.at(op->result(access.output_index)),
                                                       frames.values.at(input).logical_shape);
            const auto & output_frame = frames.values.at(op->result(access.output_index));
            const auto nominal_output = SymbolicRegion(output_frame.nominal, origins, ir::Expr(false));
            const auto nominal_request = RequiredInputRegion(access, nominal_output,
                                                               frames.values.at(input).logical_shape);
            footprints.push_back({ access.access_id, access.operand_index, access.output_index,
                                   ReadConstantRegion(request).size, ReadConstantRegion(nominal_request).size });
        }
    }
    return result;
}

GroupWindowPlan AnalyzeGroupWindows(
    const std::vector<::pir::Operation *> & topological_ops,
    const LogicalShapeTable & full_shapes,
    const std::unordered_map<const ::pir::Operation *, OperationTilePlan> & plans,
    const std::vector<::pir::Value> & escaping_outputs,
    const WindowPlanOptions & options) {
    const auto frames = AnalyzeGroupFrames(topological_ops, full_shapes, plans, escaping_outputs, options);
    GroupWindowPlan result;
    result.operations = frames.operations;
    result.tile_count = frames.tile_count;
    const auto origins = BuildTileOrigins(frames.canonical, BuildTileCoordinates(frames.canonical, ir::Expr(result.tile_id)));
    const auto inactive = ir::GE::Make(ir::Expr(result.tile_id), ir::Expr(result.tile_count));
    for (const auto & [value, frame] : frames.values) {
        auto & window = result.values[value];
        window.logical_shape = frame.logical_shape;
        window.capacity_shape = frame.capacity_shape;
        window.required_region = EmptyRegion(frame.logical_shape.size());
        window.nominal_region = SymbolicRegion(frame.nominal, origins, frame.boundary ? ir::Expr(false) : inactive);
        window.materialized_region = MaterializedRegion(frame, origins, inactive);
        if (frame.owned) window.owned_region = window.materialized_region;
        window.defined_region = frame.owned || frame.boundary ? window.materialized_region :
                                    IntersectRegions(window.materialized_region, LogicalDomain(frame.logical_shape));
        window.iteration_region = IterationRegion(frame, window.materialized_region);
    }
    for (const auto & [input, demand] : frames.boundary_inputs) {
        BoundaryInputWindow window;
        window.read_region = BoundaryReadRegion(frames, input, origins, inactive);
        const auto base = Evaluate(window.read_region, result.tile_id, 0);
        window.sizes = base.size;
        window.origin = base.begin;
        result.boundary_inputs.emplace(input, std::move(window));
    }
    for (auto * op : frames.operations) {
        auto & operands = result.operands[op];
        for (const auto & access : frames.accesses.at(op).tensor_reads) {
            const auto input = op->operand_source(access.operand_index);
            auto & input_plan = result.values.at(input);
            auto request = RequiredInputRegion(access, result.values.at(op->result(access.output_index)).iteration_region,
                                               input_plan.logical_shape);
            auto valid = IntersectRegions(request, LogicalDomain(input_plan.logical_shape));
            input_plan.required_region = CoverRegions(input_plan.required_region, request);
            operands.push_back({ access.access_id, access.operand_index, access.output_index,
                                 std::move(request), std::move(valid) });
        }
    }
    return result;
}

void GroupWindowPlan::Verify() const {
    PADDLE_ENFORCE_GT(tile_count, 0, ::common::errors::InvalidArgument("group window tile count must be positive"));
    for (int64_t tile = 0; tile <= tile_count; ++tile) {
        for (const auto & [value, window] : values) {
            const size_t rank = window.logical_shape.size();
            PADDLE_ENFORCE_EQ(window.capacity_shape.size(), rank,
                              ::common::errors::InvalidArgument("group window capacity rank mismatch"));
            for (const auto * region : { &window.nominal_region, &window.required_region, &window.materialized_region,
                                         &window.defined_region, &window.iteration_region }) {
                PADDLE_ENFORCE_EQ(region->axes.size(), rank,
                                  ::common::errors::InvalidArgument("group window region rank mismatch"));
            }
            const auto materialized = Evaluate(window.materialized_region, tile_id, tile);
            const auto defined = Evaluate(window.defined_region, tile_id, tile);
            const auto iteration = Evaluate(window.iteration_region, tile_id, tile);
            const auto domain = Evaluate(LogicalDomain(window.logical_shape), tile_id, tile);
            for (size_t axis = 0; axis < rank; ++axis) {
                PADDLE_ENFORCE_GE(window.capacity_shape[axis], materialized.size[axis],
                                  ::common::errors::InvalidArgument("UnboundedTileCapacity: tile %ld exceeds axis %zu allocation", tile, axis));
            }
            PADDLE_ENFORCE_EQ(Contains(materialized, defined) && Contains(domain, defined), true,
                              ::common::errors::InvalidArgument("InsufficientDefinedRegion: defined data leaves storage or logical domain"));
            PADDLE_ENFORCE_EQ(Contains(materialized, iteration), true,
                              ::common::errors::InvalidArgument("group iteration leaves materialized storage"));
            if (window.owned_region) {
                const auto owned = Evaluate(*window.owned_region, tile_id, tile);
                PADDLE_ENFORCE_EQ(Contains(owned, defined) && Contains(defined, owned), true,
                                  ::common::errors::InvalidArgument("ConflictingOwnedDomain: escaping writes differ from worker ownership"));
            }
            if (tile == tile_count) {
                PADDLE_ENFORCE_EQ(iteration.empty, true,
                                  ::common::errors::InvalidArgument("empty tile was revived by a materialized halo"));
            }
        }
        for (const auto & [op, reads] : operands) {
            for (const auto & read : reads) {
                const auto & input = values.at(op->operand_source(read.operand_index));
                const auto defined = Evaluate(input.defined_region, tile_id, tile);
                const auto needed = Evaluate(read.semantic_valid_region, tile_id, tile);
                PADDLE_ENFORCE_EQ(Contains(defined, needed), true,
                                  ::common::errors::InvalidArgument(
                                      "InsufficientDefinedRegion: op '%s' operand %u access %u reads unavailable image data at tile %ld",
                                      op->name(), read.operand_index, read.access_id, tile));
            }
        }
    }
}

std::unordered_map<::pir::Operation *, GroupHalo> ProjectLegacyHalos(const GroupWindowPlan & plan) {
    std::unordered_map<::pir::Operation *, GroupHalo> result;
    for (auto * op : plan.operations) {
        if (op->num_results() == 0) continue;
        const auto & window = plan.values.at(op->result(0));
        const auto nominal = Evaluate(window.nominal_region, plan.tile_id, 0);
        const auto materialized = Evaluate(window.materialized_region, plan.tile_id, 0);
        result.emplace(op, ProjectHalo(window.logical_shape, nominal, materialized));
    }
    return result;
}

void GroupWindowPlan::Dump(std::ostream & out) const {
    out << "GroupWindowPlan tiles=" << tile_count << " symbol=" << tile_id->name << '\n';
    for (auto * op : operations) {
        out << op->name() << '\n';
        for (uint32_t result = 0; result < op->num_results(); ++result) {
            const auto & window = values.at(op->result(result));
            out << "  result=" << result << " capacity=[";
            for (size_t axis = 0; axis < window.capacity_shape.size(); ++axis) {
                if (axis) out << ',';
                out << window.capacity_shape[axis];
            }
            out << "] owned=" << window.owned_region.has_value() << " materialized=";
            for (const auto & axis : window.materialized_region.axes) out << '[' << axis.begin << ',' << IntervalEnd(axis) << ')';
            out << '\n';
        }
    }
}

}  // namespace cinn::hlir::framework
