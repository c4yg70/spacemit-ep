// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_access_lowering.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/stmt_visitors.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/optim/ir_simplify.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::spe {
namespace {

ir::Expr Fold(ir::Expr expr) {
    return framework::SimplifyTileExpr(expr);
}

ir::Expr Zero() {
    return ir::Expr(int64_t(0));
}

bool IsTrue(const ir::Expr & expr) {
    const auto   folded = Fold(expr);
    const auto * flag   = folded.As<ir::UIntImm>();
    return flag != nullptr && flag->value != 0;
}

bool IsFalse(const ir::Expr & expr) {
    const auto   folded = Fold(expr);
    const auto * flag   = folded.As<ir::UIntImm>();
    return flag != nullptr && flag->value == 0;
}

void RejectFalse(const ir::Expr & condition, const char * message) {
    PADDLE_ENFORCE_EQ(IsFalse(condition), false, ::common::errors::InvalidArgument("%s", message));
}

std::vector<int64_t> LogicalShape(const TileStorageView & input) {
    std::vector<int64_t> shape;
    for (const auto & axis : input.logical_domain.axes) {
        const auto size = Fold(axis.size);
        PADDLE_ENFORCE_EQ(size.is_constant(), true,
                          ::common::errors::InvalidArgument("window lowering requires static logical shape"));
        shape.push_back(size.as_int64());
    }
    return shape;
}

ir::Expr Choose(const ir::Expr & condition, const ir::Expr & yes, const ir::Expr & no) {
    return Fold(ir::Select::Make(condition, yes, no));
}

constexpr char kTileOutputOrdinalTag[] = "spine.output_ordinal";

bool SameBound(const ir::Expr & left, const ir::Expr & right) {
    return left.defined() && right.defined() && ir::ir_utils::IRCompare(Fold(left), Fold(right));
}

bool ProveLessEqual(const ir::Expr & left, const ir::Expr & right) {
    return SameBound(left, right) || IsTrue(ir::LE::Make(left, right));
}

// Scalar folding preserves these trees: symbolic bounds are copied before
// mutation, while the literal fast path only reads its shared input leaves.
// Generic IRCopy is not an ownership guarantee for other nodes: copying an
// expression-form For reuses its loop Var and can change that Var's bounds.
bool HasPrivateFoldTree(const ir::Expr & expression, std::unordered_set<const ir::IrNode *> * ancestors) {
    if (!expression.defined()) {
        return true;
    }
    if (expression.type().lanes() != 1 || (!expression.type().is_int() && !expression.type().is_bool()) ||
        !ancestors->insert(expression.get()).second) {
        return false;
    }
    bool safe = true;
    if (const auto * variable = expression.As<ir::_Var_>()) {
        safe = variable->expr_fields().empty() && HasPrivateFoldTree(variable->lower_bound, ancestors) &&
               HasPrivateFoldTree(variable->upper_bound, ancestors);
    } else {
        switch (expression->node_type()) {
#define PRIVATE_FOLD_NODE(Op) case ir::IrNodeTy::Op:
            PRIVATE_FOLD_NODE(IntImm) PRIVATE_FOLD_NODE(UIntImm)
            PRIVATE_FOLD_NODE(Add) PRIVATE_FOLD_NODE(Sub) PRIVATE_FOLD_NODE(Mul)
            PRIVATE_FOLD_NODE(Div) PRIVATE_FOLD_NODE(Mod) PRIVATE_FOLD_NODE(Min) PRIVATE_FOLD_NODE(Max)
            PRIVATE_FOLD_NODE(EQ) PRIVATE_FOLD_NODE(NE) PRIVATE_FOLD_NODE(LT) PRIVATE_FOLD_NODE(LE)
            PRIVATE_FOLD_NODE(GT) PRIVATE_FOLD_NODE(GE) PRIVATE_FOLD_NODE(And) PRIVATE_FOLD_NODE(Or)
            PRIVATE_FOLD_NODE(Not) PRIVATE_FOLD_NODE(Cast) PRIVATE_FOLD_NODE(Select)
#undef PRIVATE_FOLD_NODE
                for (const auto * field : expression->expr_fields()) {
                    if (!HasPrivateFoldTree(*field, ancestors)) {
                        safe = false;
                        break;
                    }
                }
                break;
            default: safe = false;
        }
    }
    ancestors->erase(expression.get());
    return safe;
}

// The current C backend emits every For counter as int32_t, independently of
// its IR Var type. Bound endpoints without trusting arbitrary Var annotations.
// Min/Max retain a usable one-sided bound even when the other side is a worker
// expression, as in ceil(max(0, min(tile_size, remaining)) / step).
using LoopRanges = std::unordered_map<std::string, std::pair<int64_t, int64_t>>;

std::optional<int64_t> LoopEndpointBound(const ir::Expr & expression, bool upper, const LoopRanges & ranges) {
    if (const auto * variable = expression.As<ir::_Var_>()) {
        const auto found = ranges.find(variable->name);
        if (found == ranges.end()) {
            return std::nullopt;
        }
        return upper ? found->second.second : found->second.first;
    }
    if (const auto * value = expression.As<ir::IntImm>()) {
        return value->value;
    }
    if (const auto * cast = expression.As<ir::Cast>()) {
        if (!cast->type().is_int() || !cast->v().type().is_int() || cast->type().bits() < cast->v().type().bits()) {
            return std::nullopt;
        }
        return LoopEndpointBound(cast->v(), upper, ranges);
    }
    if (const auto * select = expression.As<ir::Select>()) {
        if (const auto * condition = select->condition.As<ir::UIntImm>()) {
            return LoopEndpointBound(condition->value ? select->true_value : select->false_value, upper, ranges);
        }
        const auto yes = LoopEndpointBound(select->true_value, upper, ranges);
        const auto no  = LoopEndpointBound(select->false_value, upper, ranges);
        if (!yes || !no) {
            return std::nullopt;
        }
        return upper ? std::max(*yes, *no) : std::min(*yes, *no);
    }
    const auto fields = expression->expr_fields();
    if (fields.size() != 2) {
        return std::nullopt;
    }
    const auto & left  = *fields[0];
    const auto & right = *fields[1];
    if (expression.As<ir::Min>() || expression.As<ir::Max>()) {
        const auto a       = LoopEndpointBound(left, upper, ranges);
        const auto b       = LoopEndpointBound(right, upper, ranges);
        const bool use_min = expression.As<ir::Min>() != nullptr;
        if (use_min == upper) {
            if (!a) {
                return b;
            }
            if (!b) {
                return a;
            }
        } else if (!a || !b) {
            return std::nullopt;
        }
        return use_min ? std::min(*a, *b) : std::max(*a, *b);
    }
    const auto narrow = [](__int128 value) -> std::optional<int64_t> {
        if (value < std::numeric_limits<int64_t>::min() || value > std::numeric_limits<int64_t>::max()) {
            return std::nullopt;
        }
        return static_cast<int64_t>(value);
    };
    if (expression.As<ir::Add>() || expression.As<ir::Sub>()) {
        const bool subtract = expression.As<ir::Sub>() != nullptr;
        const auto a        = LoopEndpointBound(left, upper, ranges);
        const auto b        = LoopEndpointBound(right, subtract ? !upper : upper, ranges);
        if (!a || !b) {
            return std::nullopt;
        }
        return narrow(subtract ? static_cast<__int128>(*a) - *b : static_cast<__int128>(*a) + *b);
    }
    if (expression.As<ir::Mul>()) {
        const auto * multiplier = right.As<ir::IntImm>();
        const auto * term       = &left;
        if (!multiplier) {
            multiplier = left.As<ir::IntImm>();
            term       = &right;
        }
        if (!multiplier) {
            return std::nullopt;
        }
        const auto value = LoopEndpointBound(*term, multiplier->value < 0 ? !upper : upper, ranges);
        return value ? narrow(static_cast<__int128>(*value) * multiplier->value) : std::nullopt;
    }
    if (expression.As<ir::Div>()) {
        const auto * divisor = right.As<ir::IntImm>();
        if (!divisor || divisor->value <= 0) {
            return std::nullopt;
        }
        const auto value = LoopEndpointBound(left, upper, ranges);
        return value ? std::optional<int64_t>(*value / divisor->value) : std::nullopt;
    }
    if (expression.As<ir::Mod>()) {
        const auto * divisor = right.As<ir::IntImm>();
        const auto   type    = left.type();
        // CodeGenC narrows a constant divisor to int before its power-of-two
        // test. Do not certify wider divisors or non-scalar signed arithmetic.
        if (!divisor || divisor->value <= 0 || divisor->value > std::numeric_limits<int32_t>::max() || !type.is_int() ||
            type.lanes() != 1 || type.bits() < 1 || type.bits() > 64) {
            return std::nullopt;
        }
        const auto minimum = LoopEndpointBound(left, false, ranges);
        const auto maximum = LoopEndpointBound(left, true, ranges);
        if (!minimum || !maximum || *minimum > *maximum) {
            return std::nullopt;
        }
        if (type.bits() < 64) {
            const auto sign_bit = int64_t(1) << (type.bits() - 1);
            if (*minimum < -sign_bit || *maximum >= sign_bit) {
                return std::nullopt;
            }
        }
        const auto modulus = divisor->value;
        if (*minimum >= 0) {
            if (*minimum / modulus == *maximum / modulus) {
                return (upper ? *maximum : *minimum) % modulus;
            }
            return upper ? std::min(*maximum, modulus - 1) : int64_t(0);
        }
        // Negative C++ remainders and CodeGenC's power-of-two bitmask both fit
        // this range. Never treat a possibly negative numerator as nonnegative.
        return upper ? modulus - 1 : -(modulus - 1);
    }
    return std::nullopt;
}

std::pair<int64_t, int64_t> VerifyEmittedLoopRange(const ir::stmt::For & loop, const LoopRanges & ranges) {
    // Check the actual emitted arithmetic before normalization can erase an
    // unsupported divisor or an overflowing numerator (for example x % -1
    // or (worker * INT64_MAX) % 1 becoming zero).
    const auto & begin    = loop->min();
    const auto & end      = loop->extent();
    const auto   minimum  = LoopEndpointBound(begin, false, ranges);
    const auto   maximum  = LoopEndpointBound(begin, true, ranges);
    const auto   last_end = LoopEndpointBound(end, true, ranges);
    PADDLE_ENFORCE_EQ(minimum && maximum && *minimum >= std::numeric_limits<int32_t>::min() &&
                          *maximum <= std::numeric_limits<int32_t>::max(),
                      true,
                      ::common::errors::InvalidArgument("For minimum exceeds or cannot prove the emitted int32 range"));
    PADDLE_ENFORCE_EQ(last_end && *last_end <= std::numeric_limits<int32_t>::max(), true,
                      ::common::errors::InvalidArgument("For end exceeds or cannot prove the emitted int32 range"));
    // Inclusive over-approximation of values observed by the body. A provably
    // empty loop may use its minimum as a harmless range for lexical checking.
    return { *minimum, *last_end > *minimum ? *last_end - 1 : *minimum };
}

void DeclareOutputOrdinal(ir::Expr ordinal, const ir::Expr & size, int64_t step) {
    auto * variable = ordinal.As<ir::_Var_>();
    if (!variable) {
        return;
    }
    // Preserve the exact canonical loop end for a unit step. The general
    // simplifier can retain (Select(...) + 0) / 1, which is equal mathematically
    // but no longer structurally identical to the For's original size.
    const auto upper = step == 1 ? size : Fold(CeilDivExpr(size, step));
    if (variable->tag == kTileOutputOrdinalTag) {
        PADDLE_ENFORCE_EQ(
            SameBound(variable->lower_bound, Zero()) && SameBound(variable->upper_bound, upper), true,
            ::common::errors::InvalidArgument("output ordinal '%s' has conflicting declarations", variable->name));
        return;
    }
    PADDLE_ENFORCE_EQ(
        variable->tag.empty(), true,
        ::common::errors::InvalidArgument("output ordinal '%s' already has another semantic tag", variable->name));
    variable->tag         = kTileOutputOrdinalTag;
    variable->lower_bound = Zero();
    variable->upper_bound = upper;
}

// Bounds on a Var are assertions until its matching lexical For is checked.
// Tensor shape metadata is not a runtime use; pointer offsets and Load/Call
// expressions remain fully traversed. Bounds themselves are checked at the
// declaration, never recursively treated as executable uses of that Var.
class TileLoopBoundsVerifier : public ir::stmt::StmtVisitor<> {
  public:
    explicit TileLoopBoundsVerifier(bool verify_counter_ranges) : verify_counter_ranges_(verify_counter_ranges) {}

    void CheckExpression(const ir::Expr & expression) {
        if (!expression.defined()) {
            return;
        }
        if (const auto * variable = expression.As<ir::_Var_>()) {
            if (!IsTileOutputOrdinal(*variable)) {
                return;
            }
            const auto found = active_.find(variable->name);
            PADDLE_ENFORCE_NE(
                found, active_.end(),
                ::common::errors::InvalidArgument("output ordinal '%s' is not dominated by its For", variable->name));
            auto &       loop     = found->second;
            const auto * declared = loop.declaration;
            if (reuse_bounds_ && loop.verified_uses.count(variable) != 0) {
                return;
            }
            CheckFoldOwnership({ variable->lower_bound, declared->lower_bound,
                                 variable->upper_bound, declared->upper_bound });
            PADDLE_ENFORCE_EQ(IsTileOutputOrdinal(*declared) &&
                                  SameBound(variable->lower_bound, declared->lower_bound) &&
                                  SameBound(variable->upper_bound, declared->upper_bound),
                              true,
                              ::common::errors::InvalidArgument("output ordinal '%s' does not match its lexical For",
                                                                variable->name));
            if (reuse_bounds_) {
                loop.verified_uses.insert(variable);
            }
            return;
        }
        if (expression.As<ir::_Tensor_>() || expression.As<ir::_Buffer_>()) {
            return;
        }
        PADDLE_ENFORCE_EQ(expression.As<ir::For>() == nullptr && expression.As<ir::PolyFor>() == nullptr, true,
                          ::common::errors::InvalidArgument("tile ordinal verification requires statement-form loops"));
        for (const auto * field : expression->expr_fields()) {
            CheckExpression(*field);
        }
    }

  protected:
    void VisitStmt(const ir::stmt::For & statement) override {
        const auto & variable = statement->loop_var();
        CheckExpression(statement->min());
        CheckExpression(statement->extent());
        std::optional<std::pair<int64_t, int64_t>> range;
        if (verify_counter_ranges_) {
            range = VerifyEmittedLoopRange(statement, ranges_);
        }
        if (IsTileOutputOrdinal(*variable.get())) {
            PADDLE_ENFORCE_EQ(
                variable->lower_bound.defined() && variable->upper_bound.defined(), true,
                ::common::errors::InvalidArgument("output ordinal '%s' has no declared bounds", variable->name));
            CheckExpression(variable->lower_bound);
            CheckExpression(variable->upper_bound);
            CheckFoldOwnership({ statement->min(), statement->extent(),
                                 variable->lower_bound, variable->upper_bound });
            // CINN's extent is the exclusive end (CodeGenC emits i<extent),
            // not a trip count. An empty actual range is vacuously contained.
            const bool empty = ProveLessEqual(statement->extent(), statement->min());
            PADDLE_ENFORCE_EQ(
                empty || (ProveLessEqual(variable->lower_bound, statement->min()) &&
                          ProveLessEqual(statement->extent(), variable->upper_bound)),
                true,
                ::common::errors::InvalidArgument(
                    "For range for output ordinal '%s' exceeds or cannot prove its declared bounds", variable->name));
        }
        PADDLE_ENFORCE_EQ(
            active_.count(variable->name), 0U,
            ::common::errors::InvalidArgument("nested tile loops must not shadow ordinal name '%s'", variable->name));
        active_.emplace(variable->name, ActiveLoop{ variable.operator->(), {} });
        if (range) {
            ranges_.emplace(variable->name, *range);
        }
        VisitBlock(statement->body());
        ranges_.erase(variable->name);
        active_.erase(variable->name);
    }

    void VisitStmt(const ir::stmt::Evaluate & statement) override { CheckExpression(statement->value()); }

    void VisitStmt(const ir::stmt::IfThenElse & statement) override {
        CheckExpression(statement->condition());
        VisitBlock(statement->true_case());
        VisitBlock(statement->false_case());
    }

    void VisitStmt(const ir::stmt::Let & statement) override {
        if (const auto * symbol = statement->symbol().As<ir::_Var_>()) {
            PADDLE_ENFORCE_EQ(IsTileOutputOrdinal(*symbol) || active_.count(symbol->name) != 0, false,
                              ::common::errors::InvalidArgument("Let cannot redefine a tile output ordinal"));
        }
        CheckExpression(statement->body());
    }

    void VisitStmt(const ir::stmt::Store & statement) override {
        CheckExpression(statement->tensor());
        CheckExpression(statement->value());
        for (const auto & index : statement->indices()) {
            CheckExpression(index);
        }
    }

    void VisitStmt(const ir::stmt::Alloc & statement) override {
        CheckExpression(statement->destination());
        for (const auto & extent : statement->extents()) {
            CheckExpression(extent);
        }
        CheckExpression(statement->condition());
        CheckExpression(statement->body());
    }

    void VisitStmt(const ir::stmt::Free & statement) override { CheckExpression(statement->destination()); }

    void VisitStmt(const ir::stmt::Schedule & statement) override {
        for (const auto & variable : statement->iter_vars()) {
            PADDLE_ENFORCE_EQ(IsTileOutputOrdinal(*variable.get()) || active_.count(variable->name) != 0, false,
                              ::common::errors::InvalidArgument("Schedule cannot redefine a tile output ordinal"));
        }
        for (const auto & value : statement->iter_values()) {
            CheckExpression(value);
        }
        VisitBlock(statement->body());
    }

  private:
    struct ActiveLoop {
        const ir::_Var_ *                       declaration;
        std::unordered_set<const ir::_Var_ *> verified_uses;
    };

    void CheckFoldOwnership(std::initializer_list<ir::Expr> expressions) {
        if (!reuse_bounds_) {
            return;
        }
        std::unordered_set<const ir::IrNode *> ancestors;
        for (const auto & expression : expressions) {
            if (!HasPrivateFoldTree(expression, &ancestors)) {
                // Preserve the complete old path for arbitrary public IR.
                // Disable before any possibly shared mutation, including all
                // successes in outer loops, and never reenable this visitor.
                reuse_bounds_ = false;
                for (auto & entry : active_) {
                    entry.second.verified_uses.clear();
                }
                return;
            }
        }
    }

    bool                                               verify_counter_ranges_;
    bool                                               reuse_bounds_ = true;
    // Only actual enclosing For ranges enter this table. Arbitrary Var bound
    // fields and a local loop borrowing a frozen-grid name add no proof facts.
    LoopRanges                                         ranges_;
    // Successful comparisons belong to this actual enclosing For only. The
    // first use is always checked, even when it is the declaration's own Var.
    std::unordered_map<std::string, ActiveLoop> active_;
};

}  // namespace

bool IsTileOutputOrdinal(const ir::_Var_ & variable) {
    return variable.tag == kTileOutputOrdinalTag;
}

void DeclareTileOutputOrdinal(ir::Expr ordinal, const ir::Expr & size, int64_t step) {
    DeclareOutputOrdinal(std::move(ordinal), size, step);
}

void VerifyTileLoopBounds(const ir::stmt::BlockRef & body) {
    PADDLE_ENFORCE_EQ(body.defined(), true,
                      ::common::errors::InvalidArgument("tile loop verification requires a body"));
    TileLoopBoundsVerifier verifier(true);
    verifier.VisitBlock(body);
}

void VerifyTileOrdinalScopes(const ir::stmt::BlockRef & body) {
    PADDLE_ENFORCE_EQ(body.defined(), true,
                      ::common::errors::InvalidArgument("tile ordinal verification requires a body"));
    TileLoopBoundsVerifier verifier(false);
    verifier.VisitBlock(body);
}

AxisBlock MakeOutputAxisBlock(const framework::AxisInterval & output, const ir::Expr & ordinal, int64_t step) {
    PADDLE_ENFORCE_GT(step, 0, ::common::errors::InvalidArgument("output block step must be positive"));
    PADDLE_ENFORCE_EQ(output.begin.defined() && output.size.defined() && ordinal.defined(), true,
                      ::common::errors::InvalidArgument("output block coordinates must be defined"));
    RejectFalse(ir::GE::Make(output.size, Zero()), "output block size must be non-negative");
    RejectFalse(ir::GE::Make(ordinal, Zero()), "output block ordinal must be non-negative");
    DeclareOutputOrdinal(ordinal, output.size, step);
    const auto index = Fold(ir::Cast::Make(common::Int(64), ordinal));
    if (const auto * constant = index.As<ir::IntImm>()) {
        PADDLE_ENFORCE_LE(constant->value, std::numeric_limits<int64_t>::max() / step,
                          ::common::errors::InvalidArgument("output block offset overflow"));
    }
    const auto offset = Fold(ir::Mul::Make(index, ir::Expr(step)));
    const auto begin  = Fold(output.begin);
    if (begin.is_constant() && offset.is_constant()) {
        PADDLE_ENFORCE_LE(begin.as_int64(), std::numeric_limits<int64_t>::max() - offset.as_int64(),
                          ::common::errors::InvalidArgument("output block logical beginning overflow"));
    }
    return { Fold(ir::Add::Make(output.begin, offset)),
             Fold(ir::Max::Make(Zero(), ir::Min::Make(ir::Expr(step), ir::Sub::Make(output.size, offset)))) };
}

NormalizedWindow2D NormalizeWindow2D(const TileStorageView &          input,
                                     const framework::OperandAccess & access,
                                     const framework::TensorRegion &  output_block,
                                     const std::vector<ir::Expr> &    fixed_coordinates,
                                     std::size_t                      input_h_axis,
                                     std::size_t                      input_w_axis) {
    const auto rank = input.logical_domain.axes.size();
    PADDLE_ENFORCE_LT(input_h_axis, rank, ::common::errors::InvalidArgument("window H axis out of range"));
    PADDLE_ENFORCE_LT(input_w_axis, rank, ::common::errors::InvalidArgument("window W axis out of range"));
    PADDLE_ENFORCE_NE(input_h_axis, input_w_axis, ::common::errors::InvalidArgument("window H/W axes must differ"));
    PADDLE_ENFORCE_EQ(fixed_coordinates.size(), rank,
                      ::common::errors::InvalidArgument("fixed window coordinates must be input-axis aligned"));

    NormalizedWindow2D result;
    result.required_guard        = input.Validate();
    result.requested_region      = framework::RequiredInputRegion(access, output_block, LogicalShape(input));
    result.semantic_valid_region = framework::IntersectRegions(result.requested_region, input.logical_domain);
    // The binding is unchanged throughout this normalization. Validate it
    // once at entry, then add each distinct read obligation to that same guard.
    const auto require_available = [&](const framework::TensorRegion & region) {
        result.required_guard =
            Fold(ir::And::Make(result.required_guard, RegionContains(input.available_region, region)));
        RejectFalse(result.required_guard, "InsufficientDefinedRegion: requested logical data is not available");
    };
    require_available(result.semantic_valid_region);
    const auto semantic_empty = framework::RegionIsEmpty(result.semantic_valid_region);
    result.has_data           = Fold(ir::Not::Make(semantic_empty));
    const auto & requested_h = result.requested_region.axes[input_h_axis];
    const auto & requested_w = result.requested_region.axes[input_w_axis];
    const auto & valid_h     = result.semantic_valid_region.axes[input_h_axis];
    const auto & valid_w     = result.semantic_valid_region.axes[input_w_axis];
    // A disjoint intersection may have an arbitrary begin. Clamp empty ranges
    // into the requested frame so all-padding windows retain well-formed ABI
    // begin/end values, with no negative count or out-of-object base pointer.
    result.valid_h_begin =
        Fold(ir::Min::Make(requested_h.size, ir::Max::Make(Zero(), ir::Sub::Make(valid_h.begin, requested_h.begin))));
    result.valid_w_begin =
        Fold(ir::Min::Make(requested_w.size, ir::Max::Make(Zero(), ir::Sub::Make(valid_w.begin, requested_w.begin))));
    result.valid_h_end       = Fold(ir::Add::Make(result.valid_h_begin, Choose(result.has_data, valid_h.size, Zero())));
    result.valid_w_end       = Fold(ir::Add::Make(result.valid_w_begin, Choose(result.has_data, valid_w.size, Zero())));
    result.start_h           = Fold(ir::Sub::Make(Zero(), result.valid_h_begin));
    result.start_w           = Fold(ir::Sub::Make(Zero(), result.valid_w_begin));
    result.stride_h_elements = input.strides_elements[input_h_axis];
    result.stride_w_elements = input.strides_elements[input_w_axis];
    result.base_offset_elements = Zero();
    result.base                 = MakeSpePadNull();
    if (IsFalse(result.has_data)) {
        return result;
    }

    auto point          = fixed_coordinates;
    point[input_h_axis] = valid_h.begin;
    point[input_w_axis] = valid_w.begin;
    framework::TensorRegion base_point;
    base_point.empty = semantic_empty;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        PADDLE_ENFORCE_EQ(point[axis].defined(), true,
                          ::common::errors::InvalidArgument("window fixed coordinate is undefined"));
        base_point.axes.push_back({ point[axis], ir::Expr(int64_t(1)) });
    }
    const auto mapped_point_guard = RegionContains(result.semantic_valid_region, base_point);
    RejectFalse(mapped_point_guard, "window fixed coordinate is outside the mapped request");
    result.required_guard = Fold(ir::And::Make(result.required_guard, mapped_point_guard));
    require_available(base_point);
    // Select legal coordinates BEFORE constructing even the integer offset.
    // Pointer formation itself remains inside spe_row_ptr's short-circuit
    // ternary, including the case where a symbolic gather becomes empty.
    for (std::size_t axis = 0; axis < rank; ++axis) {
        point[axis] = Choose(result.has_data, point[axis], input.origin[axis]);
    }
    result.base_offset_elements = input.ElemOffset(point);
    result.base =
        MakeSpeRowPointer(result.has_data, ir::Add::Make(ir::Expr(input.tensor), result.base_offset_elements));
    return result;
}

namespace {

framework::OperandAccess OutputIdentity(std::size_t rank) {
    framework::OperandAccess access;
    for (std::size_t axis = 0; axis < rank; ++axis) {
        access.input_axes.push_back({ framework::AxisAccessKind::kMapped, static_cast<int64_t>(axis), 1, 0, 1, 1 });
    }
    return access;
}

// This query proves only physical linearity. Semantic coverage stays explicit
// in NormalizePointwiseSpan's required guard, consumed by the binder verifier.
bool LinearPointwiseSuffix(const TileStorageView &          storage,
                           const framework::OperandAccess & access,
                           const framework::TensorRegion &  region,
                           std::size_t                      vector_begin,
                           bool *                           broadcast) {
    if (vector_begin > region.axes.size() || access.input_axes.size() != storage.strides_elements.size()) {
        return false;
    }
    std::vector<int64_t> mapped(region.axes.size(), -1);
    for (std::size_t input_axis = 0; input_axis < access.input_axes.size(); ++input_axis) {
        const auto & mapping = access.input_axes[input_axis];
        if (mapping.kind == framework::AxisAccessKind::kBroadcast) {
            continue;
        }
        if (mapping.kind != framework::AxisAccessKind::kMapped || mapping.scale != 1 || mapping.tap_count != 1 ||
            mapping.output_axis < 0 || static_cast<std::size_t>(mapping.output_axis) >= region.axes.size()) {
            return false;
        }
        if (mapped[mapping.output_axis] >= 0) {
            return false;
        }
        mapped[mapping.output_axis] = input_axis;
    }
    bool     has_vector      = false;
    bool     has_mapped_axis = false;
    bool     has_broadcast   = false;
    ir::Expr compact(int64_t(1));
    for (std::size_t axis = region.axes.size(); axis-- > vector_begin;) {
        has_mapped_axis |= mapped[axis] >= 0;
        if (IsTrue(ir::EQ::Make(region.axes[axis].size, ir::Expr(int64_t(1))))) {
            continue;
        }
        if (mapped[axis] < 0) {
            has_broadcast = true;
        } else {
            has_vector = true;
            if (!IsTrue(ir::EQ::Make(storage.strides_elements[mapped[axis]], compact))) {
                return false;
            }
        }
        compact = Fold(ir::Mul::Make(compact, region.axes[axis].size));
    }
    // A repeated sub-vector is not a linear vector or one scalar. Retain the
    // repetition axis in the loop rather than aliasing the kernel's span.
    if (has_vector && has_broadcast) {
        return false;
    }
    // A mapped singleton axis does not vary and must not hide broadcasting
    // on another suffix axis. A purely mapped one-element tail, however,
    // retains its original point mapping rather than becoming a broadcast.
    *broadcast = vector_begin < region.axes.size() && (has_broadcast || !has_mapped_axis);
    return true;
}

NormalizedPointwiseSpan NormalizeLinearPointwise(const TileStorageView &          storage,
                                                 const framework::OperandAccess & access,
                                                 const framework::TensorRegion &  output_block,
                                                 std::size_t                      vector_begin,
                                                 bool                             read) {
    PADDLE_ENFORCE_LE(vector_begin, output_block.axes.size(),
                      ::common::errors::InvalidArgument("pointwise vector begin is outside output rank"));
    for (std::size_t axis = 0; axis < vector_begin; ++axis) {
        PADDLE_ENFORCE_EQ(IsTrue(ir::EQ::Make(output_block.axes[axis].size, ir::Expr(int64_t(1)))), true,
                          ::common::errors::InvalidArgument("pointwise outer block axes must be scalar"));
    }
    bool broadcast = false;
    PADDLE_ENFORCE_EQ(LinearPointwiseSuffix(storage, access, output_block, vector_begin, &broadcast), true,
                      ::common::errors::InvalidArgument("pointwise span is not physically contiguous"));
    const auto requested = framework::RequiredInputRegion(access, output_block, LogicalShape(storage));
    const auto guard     = read ? storage.RequireAvailableRegion(requested) :
                                  Fold(ir::And::Make(storage.Validate(), storage.Contains(requested)));
    RejectFalse(guard, "pointwise span is outside its bound storage");
    const auto            requested_empty = framework::RegionIsEmpty(requested);
    std::vector<ir::Expr> point;
    for (std::size_t axis = 0; axis < requested.axes.size(); ++axis) {
        point.push_back(Choose(requested_empty, storage.origin[axis], requested.axes[axis].begin));
    }
    ir::Expr count(int64_t(1));
    for (std::size_t axis = vector_begin; axis < output_block.axes.size(); ++axis) {
        count = Fold(ir::Mul::Make(count, output_block.axes[axis].size));
    }
    count = Choose(framework::RegionIsEmpty(output_block), Zero(), count);
    return { storage.ElemOffset(point), count, ir::Expr(int64_t(broadcast ? 0 : 1)), broadcast, guard };
}

}  // namespace

NormalizedPointwiseSpan NormalizePointwiseSpan(const TileStorageView &          input,
                                               const framework::OperandAccess & access,
                                               const framework::TensorRegion &  output_block,
                                               std::size_t                      vector_begin) {
    return NormalizeLinearPointwise(input, access, output_block, vector_begin, true);
}

NormalizedPointwiseSpan NormalizePointwiseOutput(const TileOutput &              output,
                                                 const framework::TensorRegion & output_block,
                                                 std::size_t                     vector_begin) {
    auto       span = NormalizeLinearPointwise(output.storage, OutputIdentity(output_block.axes.size()), output_block,
                                               vector_begin, false);
    const auto defined = RegionContains(output.defined_region, output_block);
    RejectFalse(defined, "pointwise output block is outside its defined region");
    span.required_guard = Fold(ir::And::Make(span.required_guard, defined));
    return span;
}

PointwiseLoopNest MakePointwiseLoopNest(const TileOutput &                       output,
                                        const std::vector<PointwiseAccessView> & inputs,
                                        const std::string &                      variable_prefix,
                                        int64_t                                  parameter_axis) {
    PointwiseLoopNest loop;
    loop.iteration_region = framework::IntersectRegions(output.iteration_region, output.defined_region);
    const auto rank       = loop.iteration_region.axes.size();
    PADDLE_ENFORCE_EQ(parameter_axis >= -1 && parameter_axis < static_cast<int64_t>(rank), true,
                      ::common::errors::InvalidArgument("pointwise parameter axis is outside output rank"));
    loop.vector_begin   = rank;
    const auto identity = OutputIdentity(rank);
    for (std::size_t axis = rank; axis-- > 0;) {
        if (parameter_axis >= 0 && axis <= static_cast<std::size_t>(parameter_axis)) {
            break;
        }
        bool broadcast = false;
        if (!LinearPointwiseSuffix(output.storage, identity, loop.iteration_region, axis, &broadcast)) {
            break;
        }
        bool contiguous = true;
        for (const auto & input : inputs) {
            PADDLE_ENFORCE_NOT_NULL(input.storage, ::common::errors::InvalidArgument("pointwise storage is missing"));
            PADDLE_ENFORCE_NOT_NULL(input.access, ::common::errors::InvalidArgument("pointwise descriptor is missing"));
            if (!LinearPointwiseSuffix(*input.storage, *input.access, loop.iteration_region, axis, &broadcast)) {
                contiguous = false;
                break;
            }
        }
        if (!contiguous) {
            break;
        }
        loop.vector_begin = axis;
    }
    const auto iteration_empty = framework::RegionIsEmpty(loop.iteration_region);
    loop.output_block       = loop.iteration_region;
    loop.output_block.empty    = iteration_empty;
    for (std::size_t axis = 0; axis < loop.vector_begin; ++axis) {
        loop.ordinals.emplace_back(variable_prefix + std::to_string(axis), common::Int(64));
        loop.output_block.axes[axis] = {
            MakeOutputAxisBlock(loop.iteration_region.axes[axis], ir::Expr(loop.ordinals.back()), 1).logical_begin,
            ir::Expr(int64_t(1))
        };
    }
    loop.vector_count = ir::Expr(int64_t(1));
    for (std::size_t axis = loop.vector_begin; axis < rank; ++axis) {
        loop.vector_count = Fold(ir::Mul::Make(loop.vector_count, loop.output_block.axes[axis].size));
    }
    loop.vector_count = Choose(iteration_empty, Zero(), loop.vector_count);
    return loop;
}

namespace {

// The complete row range must be either a repeated row or affine at one
// positive pitch. Singleton extents do not decide semantic broadcasting.
bool LinearPointwiseRows(const TileStorageView & storage, const framework::OperandAccess & access,
                         const framework::TensorRegion & region, std::size_t begin, std::size_t end,
                         ir::Expr * pitch, bool * broadcast) {
    std::vector<int64_t> mapped(region.axes.size(), -1);
    for (std::size_t axis = 0; axis < access.input_axes.size(); ++axis) {
        const auto & mapping = access.input_axes[axis];
        if (mapping.kind == framework::AxisAccessKind::kBroadcast) continue;
        if (mapping.kind != framework::AxisAccessKind::kMapped || mapping.scale != 1 || mapping.tap_count != 1 ||
            mapping.output_axis < 0 || static_cast<std::size_t>(mapping.output_axis) >= mapped.size() ||
            mapped[mapping.output_axis] >= 0) return false;
        mapped[mapping.output_axis] = axis;
    }
    bool any_mapped = false, varying_mapped = false, varying_broadcast = false;
    ir::Expr extent(int64_t(1));
    *pitch = ir::Expr(int64_t(0));
    for (std::size_t axis = end; axis-- > begin;) {
        any_mapped |= mapped[axis] >= 0;
        if (IsTrue(ir::EQ::Make(region.axes[axis].size, ir::Expr(int64_t(1))))) continue;
        if (mapped[axis] < 0) {
            varying_broadcast = true;
        } else {
            const auto stride = storage.strides_elements[mapped[axis]];
            if (!IsTrue(ir::GT::Make(stride, Zero()))) return false;
            if (!varying_mapped) *pitch = stride;
            else if (!IsTrue(ir::EQ::Make(stride, Fold(ir::Mul::Make(extent, *pitch))))) return false;
            varying_mapped = true;
        }
        extent = Fold(ir::Mul::Make(extent, region.axes[axis].size));
    }
    if (varying_mapped && varying_broadcast) return false;
    *broadcast = varying_broadcast || (begin < end && !any_mapped);
    return true;
}

}  // namespace

framework::TensorRegion PointwiseCoveredBlock(const PointwiseLoopNest & loop, std::size_t column_begin) {
    auto covered = loop.output_block;
    for (std::size_t axis = loop.vector_begin; axis < column_begin; ++axis)
        covered.axes[axis] = loop.iteration_region.axes[axis];
    return covered;
}

ir::Expr PointwiseRectangleGuard(const TileOutput & output, const TileStorageView & input,
                                 const framework::OperandAccess & access,
                                 const framework::TensorRegion & covered_block) {
    const auto requested = framework::RequiredInputRegion(access, covered_block, LogicalShape(input));
    auto guard = Fold(ir::And::Make(input.RequireAvailableRegion(requested), output.storage.Validate()));
    guard = Fold(ir::And::Make(guard, output.storage.Contains(covered_block)));
    guard = Fold(ir::And::Make(guard, RegionContains(output.defined_region, covered_block)));
    RejectFalse(guard, "pointwise rectangle is outside its bound or defined region");
    return guard;
}

Pointwise2DLoopNest MakePointwise2DLoopNest(const TileOutput & output,
                                           const std::vector<PointwiseAccessView> & inputs,
                                           const std::string & variable_prefix) {
    Pointwise2DLoopNest result;
    result.loop = MakePointwiseLoopNest(output, inputs, variable_prefix);
    result.column_begin = result.loop.vector_begin;
    auto & loop = result.loop;
    const auto identity = OutputIdentity(loop.iteration_region.axes.size());
    const auto legal_rows = [&](const TileStorageView & storage, const framework::OperandAccess & access,
                                std::size_t candidate) {
        ir::Expr pitch;
        bool broadcast;
        if (!LinearPointwiseRows(storage, access, loop.iteration_region, candidate,
                                  result.column_begin, &pitch, &broadcast)) return false;
        if (IsTrue(ir::EQ::Make(pitch, Zero()))) return true;  // one row: canonical pitch assigned below
        // Capacities bound dynamic active columns without guessing a symbolic
        // inequality. A row pitch must not overlap the next logical row.
        ir::Expr column_capacity(int64_t(1));
        for (std::size_t axis = 0; axis < access.input_axes.size(); ++axis) {
            const auto & mapping = access.input_axes[axis];
            if (mapping.kind == framework::AxisAccessKind::kMapped &&
                mapping.output_axis >= static_cast<int64_t>(result.column_begin))
                column_capacity = Fold(ir::Mul::Make(column_capacity, ir::Expr(storage.capacity_shape[axis])));
        }
        return IsTrue(ir::GE::Make(pitch, column_capacity));
    };
    std::size_t row_begin = result.column_begin;
    for (std::size_t candidate = row_begin; candidate-- > 0;) {
        if (!legal_rows(output.storage, identity, candidate)) break;
        bool legal = true;
        for (const auto & input : inputs) {
            if (!legal_rows(*input.storage, *input.access, candidate)) { legal = false; break; }
        }
        if (!legal) break;
        row_begin = candidate;
    }
    ir::Expr rows(int64_t(1));
    for (std::size_t axis = row_begin; axis < result.column_begin; ++axis) {
        rows = Fold(ir::Mul::Make(rows, loop.iteration_region.axes[axis].size));
        loop.output_block.axes[axis] = { loop.iteration_region.axes[axis].begin, ir::Expr(int64_t(1)) };
    }
    loop.vector_begin = row_begin;
    loop.ordinals.resize(row_begin);
    result.covered_block = PointwiseCoveredBlock(loop, result.column_begin);
    const auto out_span = NormalizePointwiseOutput(output, loop.output_block, result.column_begin);
    ir::Expr out_pitch;
    bool out_broadcast;
    LinearPointwiseRows(output.storage, identity, loop.iteration_region, row_begin, result.column_begin,
                         &out_pitch, &out_broadcast);
    out_pitch = IsTrue(ir::EQ::Make(out_pitch, Zero())) ? loop.vector_count : out_pitch;
    result.output = { out_span.element_offset, rows, loop.vector_count, out_pitch, out_span.required_guard };
    for (const auto & input : inputs) {
        const auto span = NormalizePointwiseSpan(*input.storage, *input.access, loop.output_block, result.column_begin);
        ir::Expr pitch;
        bool broadcast;
        LinearPointwiseRows(*input.storage, *input.access, loop.iteration_region, row_begin, result.column_begin,
                             &pitch, &broadcast);
        const auto guard = PointwiseRectangleGuard(output, *input.storage, *input.access, result.covered_block);
        result.output.required_guard = Fold(ir::And::Make(result.output.required_guard, guard));
        const auto cols = span.broadcast ? ir::Expr(int64_t(1)) : loop.vector_count;
        pitch = IsTrue(ir::EQ::Make(pitch, Zero())) ? cols : pitch;
        result.inputs.push_back({ span.element_offset, broadcast ? ir::Expr(int64_t(1)) : rows,
                                  cols, pitch, guard });
    }
    loop.vector_count = Fold(ir::Mul::Make(rows, loop.vector_count));
    return result;
}

PointwiseRowFold FoldPointwiseRows(PointwiseLoopNest *              loop,
                                   const TileStorageView &          input,
                                   const framework::OperandAccess & access,
                                   const TileOutput &               output) {
    PADDLE_ENFORCE_NOT_NULL(loop, ::common::errors::InvalidArgument("pointwise loop nest is missing"));
    // The unfolded form is the single contiguous call: one row, and a unit row
    // stride the kernel never consumes at n == 1.
    PointwiseRowFold fold{ ir::Expr(int64_t(1)), ir::Expr(int64_t(1)), ir::Expr(int64_t(1)) };
    const auto       vector_begin = loop->vector_begin;
    if (vector_begin == 0) {
        return fold;
    }
    const auto input_axis = [&access](std::size_t output_axis) -> int64_t {
        for (std::size_t axis = 0; axis < access.input_axes.size(); ++axis) {
            const auto & mapping = access.input_axes[axis];
            if (mapping.kind == framework::AxisAccessKind::kMapped &&
                mapping.output_axis == static_cast<int64_t>(output_axis)) {
                return axis;
            }
        }
        return -1;
    };
    const auto row_axis = vector_begin - 1;
    const auto mapped   = input_axis(row_axis);
    PADDLE_ENFORCE_EQ(mapped >= 0 || IsTrue(ir::EQ::Make(loop->iteration_region.axes[row_axis].size,
                                                         ir::Expr(int64_t(1)))),
                      true, ::common::errors::InvalidArgument("row-folded axis must be mapped or scalar"));
    fold.input_row_stride  = mapped >= 0 ? input.strides_elements[mapped] : ir::Expr(int64_t(0));
    fold.output_row_stride = output.storage.strides_elements[row_axis];
    std::size_t row_begin  = row_axis;
    while (row_begin > 0) {
        const auto outer    = row_begin - 1;
        const auto in_outer = input_axis(outer);
        const auto in_inner = input_axis(row_begin);
        if (in_outer < 0 || in_inner < 0 ||
            !IsTrue(ir::EQ::Make(input.strides_elements[in_outer],
                                 Fold(ir::Mul::Make(loop->iteration_region.axes[row_begin].size,
                                                    input.strides_elements[in_inner])))) ||
            !IsTrue(ir::EQ::Make(output.storage.strides_elements[outer],
                                 Fold(ir::Mul::Make(loop->iteration_region.axes[row_begin].size,
                                                    output.storage.strides_elements[row_begin]))))) {
            break;
        }
        row_begin = outer;
    }
    for (std::size_t axis = row_begin; axis < vector_begin; ++axis) {
        fold.rows                     = Fold(ir::Mul::Make(fold.rows, loop->iteration_region.axes[axis].size));
        loop->output_block.axes[axis] = { loop->iteration_region.axes[axis].begin, ir::Expr(int64_t(1)) };
    }
    loop->vector_begin = row_begin;
    loop->ordinals.resize(row_begin);
    return fold;
}

ir::stmt::BlockRef WrapPointwiseLoopNest(const PointwiseLoopNest & loop, ir::stmt::BlockRef body) {
    const auto nonempty = Fold(ir::GT::Make(loop.vector_count, Zero()));
    if (IsFalse(nonempty)) {
        return ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
    }
    if (!IsTrue(nonempty)) {
        body = ir::stmt::BlockRef({ ir::stmt::IfThenElse(nonempty, body) });
    }
    for (std::size_t axis = loop.vector_begin; axis-- > 0;) {
        body = ir::stmt::BlockRef({ ir::stmt::For(loop.ordinals[axis], Zero(), loop.iteration_region.axes[axis].size,
                                                  ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    }
    return body;
}

bool CanCoalesceAxes(const TileStorageView &         storage,
                     const framework::TensorRegion & region,
                     std::size_t                     outer_axis,
                     std::size_t                     inner_axis) {
    PADDLE_ENFORCE_LT(outer_axis, storage.capacity_shape.size(),
                      ::common::errors::InvalidArgument("coalescing axis out of range"));
    PADDLE_ENFORCE_LT(inner_axis, storage.capacity_shape.size(),
                      ::common::errors::InvalidArgument("coalescing axis out of range"));
    if (outer_axis + 1 != inner_axis || region.axes.size() != storage.capacity_shape.size()) {
        return false;
    }
    const auto guard = storage.Validate();
    if (!IsTrue(guard) || !IsTrue(RegionContains(storage.available_region, region))) {
        return false;
    }
    return IsTrue(ir::EQ::Make(storage.strides_elements[outer_axis],
                               ir::Mul::Make(region.axes[inner_axis].size, storage.strides_elements[inner_axis])));
}

}  // namespace cinn::hlir::spe
