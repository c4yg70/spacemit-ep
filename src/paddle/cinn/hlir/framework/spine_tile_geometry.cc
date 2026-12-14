// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paddle/cinn/common/ir_util.h"
#include "paddle/cinn/ir/ir_mutator.h"
#include "paddle/cinn/ir/op/ir_operators.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/cinn/optim/ir_simplify.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/op_result.h"

namespace cinn::hlir::framework {
namespace {

struct NodePairHash {
    size_t operator()(const std::pair<const ir::IrNode *, const ir::IrNode *> & p) const noexcept {
        const auto h1 = reinterpret_cast<uintptr_t>(p.first);
        const auto h2 = reinterpret_cast<uintptr_t>(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

bool IsPureTileExprImpl(const ir::Expr & e, std::unordered_map<const ir::IrNode *, bool> & pure_memo) {
    if (!e.defined()) return true;
    const auto * ptr = e.get();
    if (const auto it = pure_memo.find(ptr); it != pure_memo.end()) return it->second;
    bool pure = false;
    if (e.type().lanes() == 1 && (e.type().is_int() || e.type().is_bool())) {
        if (e.As<ir::IntImm>() || e.As<ir::UIntImm>()) {
            pure = true;
        } else if (const auto * var = e.As<ir::_Var_>()) {
            pure = IsPureTileExprImpl(var->lower_bound, pure_memo) && IsPureTileExprImpl(var->upper_bound, pure_memo);
        } else {
            switch (e->node_type()) {
#define PURE_TILE_NODE(Op) case ir::IrNodeTy::Op:
                PURE_TILE_NODE(Add) PURE_TILE_NODE(Sub) PURE_TILE_NODE(Mul)
                PURE_TILE_NODE(Div) PURE_TILE_NODE(Mod) PURE_TILE_NODE(Min) PURE_TILE_NODE(Max)
                PURE_TILE_NODE(EQ) PURE_TILE_NODE(NE) PURE_TILE_NODE(LT) PURE_TILE_NODE(LE)
                PURE_TILE_NODE(GT) PURE_TILE_NODE(GE) PURE_TILE_NODE(And) PURE_TILE_NODE(Or)
                PURE_TILE_NODE(Not) PURE_TILE_NODE(Cast) PURE_TILE_NODE(Select)
#undef PURE_TILE_NODE
                    pure = true;
                    for (const auto * child : e->expr_fields()) {
                        if (!IsPureTileExprImpl(*child, pure_memo)) {
                            pure = false;
                            break;
                        }
                    }
                    break;
                default:
                    pure = false;
                    break;
            }
        }
    }
    pure_memo.emplace(ptr, pure);
    return pure;
}

bool SamePureTileExprImpl(const ir::Expr &                                                         a,
                          const ir::Expr &                                                         b,
                          std::unordered_map<const ir::IrNode *, bool> &                           pure_memo,
                          std::unordered_map<std::pair<const ir::IrNode *, const ir::IrNode *>, bool, NodePairHash> & eq_memo) {
    if (!a.defined() || !b.defined()) return !a.defined() && !b.defined();
    if (a.get() == b.get()) return IsPureTileExprImpl(a, pure_memo);
    const auto key = std::make_pair(a.get(), b.get());
    if (const auto it = eq_memo.find(key); it != eq_memo.end()) return it->second;
    bool same = false;
    if (a->node_type() == b->node_type() && a.type() == b.type() && a.type().lanes() == 1 &&
        (a.type().is_int() || a.type().is_bool())) {
        if (const auto * left = a.As<ir::IntImm>()) {
            same = left->value == b.As<ir::IntImm>()->value;
        } else if (const auto * left = a.As<ir::UIntImm>()) {
            same = left->value == b.As<ir::UIntImm>()->value;
        } else if (const auto * left = a.As<ir::_Var_>()) {
            const auto * right = b.As<ir::_Var_>();
            same = left->name == right->name && left->tag == right->tag &&
                   SamePureTileExprImpl(left->lower_bound, right->lower_bound, pure_memo, eq_memo) &&
                   SamePureTileExprImpl(left->upper_bound, right->upper_bound, pure_memo, eq_memo);
        } else {
            switch (a->node_type()) {
#define PURE_TILE_NODE(Op) case ir::IrNodeTy::Op:
                PURE_TILE_NODE(Add) PURE_TILE_NODE(Sub) PURE_TILE_NODE(Mul)
                PURE_TILE_NODE(Div) PURE_TILE_NODE(Mod) PURE_TILE_NODE(Min) PURE_TILE_NODE(Max)
                PURE_TILE_NODE(EQ) PURE_TILE_NODE(NE) PURE_TILE_NODE(LT) PURE_TILE_NODE(LE)
                PURE_TILE_NODE(GT) PURE_TILE_NODE(GE) PURE_TILE_NODE(And) PURE_TILE_NODE(Or)
                PURE_TILE_NODE(Not) PURE_TILE_NODE(Cast) PURE_TILE_NODE(Select)
#undef PURE_TILE_NODE
                {
                    const auto left = a->expr_fields();
                    const auto right = b->expr_fields();
                    same = left.size() == right.size();
                    for (size_t i = 0; same && i < left.size(); ++i) {
                        if (!SamePureTileExprImpl(*left[i], *right[i], pure_memo, eq_memo)) same = false;
                    }
                    break;
                }
                default:
                    same = false;
                    break;
            }
        }
    }
    eq_memo.emplace(key, same);
    return same;
}

// Exact equality for pure scalar coordinate expressions. Proof metadata is
// part of variable identity: an ordinal with different bounds or a different
// tag must remain visible to the binder. Loads, calls and floating arithmetic
// are deliberately outside the idempotence rules used here.
bool SamePureTileExpr(const ir::Expr & a, const ir::Expr & b) {
    std::unordered_map<const ir::IrNode *, bool> pure_memo;
    std::unordered_map<std::pair<const ir::IrNode *, const ir::IrNode *>, bool, NodePairHash> eq_memo;
    return SamePureTileExprImpl(a, b, pure_memo, eq_memo);
}

template <typename Op>
bool AppendUniqueTileTerms(const ir::Expr &                                                         expression,
                           std::vector<ir::Expr> *                                                  terms,
                           std::unordered_map<const ir::IrNode *, bool> &                           pure_memo,
                           std::unordered_map<std::pair<const ir::IrNode *, const ir::IrNode *>, bool, NodePairHash> & eq_memo) {
    if (const auto * node = expression.As<Op>()) {
        const bool left = AppendUniqueTileTerms<Op>(node->a(), terms, pure_memo, eq_memo);
        const bool right = AppendUniqueTileTerms<Op>(node->b(), terms, pure_memo, eq_memo);
        return left || right;
    }
    for (const auto & term : *terms) {
        if (SamePureTileExprImpl(term, expression, pure_memo, eq_memo)) return true;
    }
    terms->push_back(expression);
    return false;
}

template <typename Op>
void FoldIdempotentTileTerms(ir::Expr * expression) {
    // An intervening call/load can invalidate equality of otherwise identical
    // variable reads. Require the complete associative tree to be pure.
    std::unordered_map<const ir::IrNode *, bool> pure_memo;
    if (!IsPureTileExprImpl(*expression, pure_memo)) return;
    std::unordered_map<std::pair<const ir::IrNode *, const ir::IrNode *>, bool, NodePairHash> eq_memo;
    std::vector<ir::Expr> terms;
    if (!AppendUniqueTileTerms<Op>(*expression, &terms, pure_memo, eq_memo)) return;
    auto result = terms.front();
    for (size_t i = 1; i < terms.size(); ++i) result = Op::Make(result, terms[i]);
    *expression = std::move(result);
}

// Preserve the visitor's exact operation grouping and result type. Callers
// validate literal kinds before entering; no general constant folder is used.
template <typename Op>
ir::Expr FoldIntegerBinary(const ir::Expr & lhs, const ir::Expr & rhs, const common::Type & type) {
    const auto * a = lhs.As<ir::IntImm>();
    const auto * b = rhs.As<ir::IntImm>();
    if constexpr (std::is_same_v<Op, ir::Div> || std::is_same_v<Op, ir::Mod>) {
        PADDLE_ENFORCE_NE(b->value, 0, ::common::errors::InvalidArgument("logical tile coordinate division by zero"));
    }
    if constexpr (std::is_same_v<Op, ir::Min>) {
        return a->value <= b->value ? lhs : rhs;
    } else if constexpr (std::is_same_v<Op, ir::Max>) {
        return a->value >= b->value ? lhs : rhs;
    } else if constexpr (std::is_same_v<Op, ir::EQ>) {
        return ir::Expr(a->value == b->value);
    } else if constexpr (std::is_same_v<Op, ir::NE>) {
        return ir::Expr(a->value != b->value);
    } else if constexpr (std::is_same_v<Op, ir::LT>) {
        return ir::Expr(a->value < b->value);
    } else if constexpr (std::is_same_v<Op, ir::LE>) {
        return ir::Expr(a->value <= b->value);
    } else if constexpr (std::is_same_v<Op, ir::GT>) {
        return ir::Expr(a->value > b->value);
    } else if constexpr (std::is_same_v<Op, ir::GE>) {
        return ir::Expr(a->value >= b->value);
    } else if constexpr (std::is_same_v<Op, ir::Div> || std::is_same_v<Op, ir::Mod>) {
        PADDLE_ENFORCE_EQ(a->value == std::numeric_limits<int64_t>::min() && b->value == -1, false,
                          ::common::errors::InvalidArgument("logical tile coordinate division overflows int64"));
        int64_t value;
        if constexpr (std::is_same_v<Op, ir::Div>) {
            value = a->value / b->value;
        } else {
            value = a->value % b->value;
        }
        return ir::Expr(cinn::common::make_shared<ir::IntImm>(type, value));
    } else {
        int64_t value;
        bool    overflow;
        if constexpr (std::is_same_v<Op, ir::Add>) {
            overflow = __builtin_add_overflow(a->value, b->value, &value);
        } else if constexpr (std::is_same_v<Op, ir::Sub>) {
            overflow = __builtin_sub_overflow(a->value, b->value, &value);
        } else {
            static_assert(std::is_same_v<Op, ir::Mul>);
            overflow = __builtin_mul_overflow(a->value, b->value, &value);
        }
        PADDLE_ENFORCE_EQ(overflow, false,
                          ::common::errors::InvalidArgument("logical tile coordinate arithmetic overflows int64"));
        return ir::Expr(cinn::common::make_shared<ir::IntImm>(type, value));
    }
}

bool IsInt64Literal(const ir::Expr & expression) {
    return expression.defined() && expression.As<ir::IntImm>() && expression.type() == common::Int(64);
}

template <typename Op>
std::optional<ir::Expr> FoldLiteralBinary(const ir::Expr & lhs, const ir::Expr & rhs, const common::Type & type) {
    if constexpr (std::is_same_v<Op, ir::And> || std::is_same_v<Op, ir::Or>) {
        const auto * a = lhs.As<ir::UIntImm>();
        const auto * b = rhs.As<ir::UIntImm>();
        if (a && b && lhs.type() == common::Bool() && rhs.type() == common::Bool()) {
            if constexpr (std::is_same_v<Op, ir::And>) {
                return ir::Expr(a->value != 0 && b->value != 0);
            } else {
                return ir::Expr(a->value != 0 || b->value != 0);
            }
        }
    } else {
        // Other widths/types retain the existing IR factory's promotion rules.
        if (IsInt64Literal(lhs) && IsInt64Literal(rhs) && lhs.type() == rhs.type()) {
            return FoldIntegerBinary<Op>(lhs, rhs, type);
        }
    }
    return std::nullopt;
}

// The general simplifier preserves constant Min/Max nodes and compares
// integer constants through double. Resolve these geometry facts first.
class TileConstantFolder : public ir::IRMutator<> {
  public:
    using ir::IRMutator<>::Visit;
    void operator()(ir::Expr * expression) { FoldNode(expression); }

    void FoldNode(ir::Expr * expression) {
        if (!expression || !expression->defined()) return;
        const auto * key = expression->get();
        if (const auto it = visited_.find(key); it != visited_.end()) {
            *expression = it->second;
            return;
        }
        keep_alive_.push_back(*expression);
        Visit(expression, expression);
        visited_.emplace(key, *expression);
    }

#define FOLD_TILE_BINARY(Op) \
    void Visit(const ir::Op *, ir::Expr * expression) override { FoldBinary<ir::Op>(expression); }
    FOLD_TILE_BINARY(Add)
    FOLD_TILE_BINARY(Sub)
    FOLD_TILE_BINARY(Mul)
    FOLD_TILE_BINARY(Div)
    FOLD_TILE_BINARY(Mod)
    FOLD_TILE_BINARY(Min)
    FOLD_TILE_BINARY(Max)
    FOLD_TILE_BINARY(EQ)
    FOLD_TILE_BINARY(NE)
    FOLD_TILE_BINARY(LT)
    FOLD_TILE_BINARY(LE)
    FOLD_TILE_BINARY(GT)
    FOLD_TILE_BINARY(GE)
#undef FOLD_TILE_BINARY

    void Visit(const ir::Cast *, ir::Expr * expression) override {
        auto * node = expression->As<ir::Cast>();
        FoldNode(&node->v());
        optim::SimplifyCast(expression);
    }

    void Visit(const ir::Select *, ir::Expr * expression) override {
        auto * node = expression->As<ir::Select>();
        FoldNode(&node->condition);
        if (const auto * condition = node->condition.As<ir::UIntImm>()) {
            *expression = condition->value ? node->true_value : node->false_value;
            FoldNode(expression);
            return;
        }
        FoldNode(&node->true_value);
        FoldNode(&node->false_value);
        // A region-wide empty flag often selects the same full-axis extent
        // from two requests. Keep those axes independent of that flag.
        if (node->true_value.type() == node->false_value.type()) {
            if (const auto * a = node->true_value.As<ir::IntImm>()) {
                const auto * b = node->false_value.As<ir::IntImm>();
                if (b && a->value == b->value) *expression = node->true_value;
            } else if (const auto * a = node->true_value.As<ir::UIntImm>()) {
                const auto * b = node->false_value.As<ir::UIntImm>();
                if (b && a->value == b->value) *expression = node->true_value;
            }
        }
    }

    void Visit(const ir::And *, ir::Expr * expression) override { FoldBoolean<ir::And>(expression); }
    void Visit(const ir::Or *, ir::Expr * expression) override { FoldBoolean<ir::Or>(expression); }
    void Visit(const ir::Not *, ir::Expr * expression) override {
        auto * node = expression->As<ir::Not>();
        FoldNode(&node->v());
        if (const auto * value = node->v().As<ir::UIntImm>()) {
            *expression = ir::Expr(value->value == 0);
        }
    }

  private:
    std::unordered_map<const ir::IrNode *, ir::Expr> visited_;
    std::vector<ir::Expr>                            keep_alive_;

    template <typename Op>
    void FoldBoolean(ir::Expr * expression) {
        auto * node = expression->As<Op>();
        FoldNode(&node->a());
        FoldNode(&node->b());
        constexpr bool absorbing = std::is_same_v<Op, ir::Or>;
        const auto * a = node->a().template As<ir::UIntImm>();
        const auto * b = node->b().template As<ir::UIntImm>();
        if (a) {
            *expression = (a->value != 0) == absorbing ? ir::Expr(absorbing) : node->b();
        } else if (b) {
            *expression = (b->value != 0) == absorbing ? ir::Expr(absorbing) : node->a();
        } else {
            FoldIdempotentTileTerms<Op>(expression);
        }
    }

    template <typename Op>
    void FoldBinary(ir::Expr * expression) {
        auto * node = expression->As<Op>();
        FoldNode(&node->a());
        FoldNode(&node->b());
        const auto * a = node->a().template As<ir::IntImm>();
        const auto * b = node->b().template As<ir::IntImm>();
        if constexpr (std::is_same_v<Op, ir::Div> || std::is_same_v<Op, ir::Mod>) {
            // A symbolic numerator does not make a constant zero divisor safe.
            // Reject before the generic arithmetic normalizer performs `%`.
            if (b) {
                PADDLE_ENFORCE_NE(b->value, 0,
                                 ::common::errors::InvalidArgument("logical tile coordinate division by zero"));
            }
        }
        if (!a || !b) {
            if constexpr (std::is_same_v<Op, ir::Min> || std::is_same_v<Op, ir::Max>) {
                FoldIdempotentTileTerms<Op>(expression);
            }
            return;
        }
        *expression = FoldIntegerBinary<Op>(node->a(), node->b(), expression->type());
    }
};

// Candidate budgets repeatedly evaluate constant geometry. Supported literal
// operands use the same checked scalar rules as the visitor without rebuilding
// binary nodes. Other types retain the existing factory/folder path.
std::optional<ir::Expr> FoldConstantTileExpr(const ir::Expr & expression) {
    if (expression.As<ir::IntImm>() || expression.As<ir::UIntImm>() || expression.As<ir::FloatImm>()) {
        return expression;
    }
    if (const auto * select = expression.As<ir::Select>()) {
        const auto condition = FoldConstantTileExpr(select->condition);
        if (!condition || !condition->As<ir::UIntImm>()) return std::nullopt;
        return FoldConstantTileExpr(condition->As<ir::UIntImm>()->value ? select->true_value : select->false_value);
    }
    ir::Expr result;
    if (const auto * cast = expression.As<ir::Cast>()) {
        const auto value = FoldConstantTileExpr(cast->v());
        if (!value) return std::nullopt;
        result = ir::Cast::Make(expression.type(), *value);
    } else if (const auto * logical_not = expression.As<ir::Not>()) {
        const auto value = FoldConstantTileExpr(logical_not->v());
        if (!value) return std::nullopt;
        result = ir::Not::Make(*value);
    } else {
#define FOLD_STATIC_TILE_BINARY(Op) \
        if (const auto * node = expression.As<ir::Op>()) { \
            const auto a = FoldConstantTileExpr(node->a()); \
            if (!a) return std::nullopt; \
            const auto b = FoldConstantTileExpr(node->b()); \
            if (!b) return std::nullopt; \
            if (const auto folded = FoldLiteralBinary<ir::Op>(*a, *b, expression.type())) return folded; \
            result = ir::Op::Make(*a, *b); \
        } else
        FOLD_STATIC_TILE_BINARY(Add)
        FOLD_STATIC_TILE_BINARY(Sub)
        FOLD_STATIC_TILE_BINARY(Mul)
        FOLD_STATIC_TILE_BINARY(Div)
        FOLD_STATIC_TILE_BINARY(Mod)
        FOLD_STATIC_TILE_BINARY(Min)
        FOLD_STATIC_TILE_BINARY(Max)
        FOLD_STATIC_TILE_BINARY(EQ)
        FOLD_STATIC_TILE_BINARY(NE)
        FOLD_STATIC_TILE_BINARY(LT)
        FOLD_STATIC_TILE_BINARY(LE)
        FOLD_STATIC_TILE_BINARY(GT)
        FOLD_STATIC_TILE_BINARY(GE)
        FOLD_STATIC_TILE_BINARY(And)
        FOLD_STATIC_TILE_BINARY(Or)
        { return std::nullopt; }
#undef FOLD_STATIC_TILE_BINARY
    }
    TileConstantFolder()(&result);
    return result.is_constant() ? std::optional<ir::Expr>(result) : std::nullopt;
}

ir::Expr Fold(const ir::Expr & expr) { return SimplifyTileExpr(expr); }
ir::Expr Zero() { return ir::Expr(int64_t(0)); }
ir::Expr Choose(const ir::Expr & condition, const ir::Expr & yes, const ir::Expr & no) {
    return Fold(ir::Select::Make(condition, yes, no));
}

bool IsTrue(const ir::Expr & expression) {
    const auto folded = Fold(expression);
    const auto * value = folded.As<ir::UIntImm>();
    return value && value->value != 0;
}

// Reject static overflow before constructing IR: the ordinary CINN constant
// folder performs signed arithmetic without checking representability.
template <typename Op>
ir::Expr CheckedArithmetic(const ir::Expr & lhs, const ir::Expr & rhs) {
    if (lhs.defined() && rhs.defined()) {
        if (const auto value = FoldLiteralBinary<Op>(lhs, rhs, lhs.type())) {
            return *value;
        }
    }
    return Fold(Op::Make(lhs, rhs));
}

void CheckInterval(const AxisInterval & interval) {
    PADDLE_ENFORCE_EQ(interval.begin.defined() && interval.size.defined(), true,
                      ::common::errors::InvalidArgument("logical interval needs a begin and size"));
    const auto size = interval.size.As<ir::IntImm>() ? interval.size : Fold(interval.size);
    if (const auto * constant = size.As<ir::IntImm>()) {
        PADDLE_ENFORCE_GE(constant->value, 0, ::common::errors::InvalidArgument("logical interval size is negative"));
    }
}

void CheckMappedAxis(const AxisAccess & axis, size_t output_rank) {
    if (axis.kind != AxisAccessKind::kMapped) {
        return;
    }
    PADDLE_ENFORCE_GE(axis.output_axis, 0, ::common::errors::InvalidArgument("negative mapped output axis"));
    PADDLE_ENFORCE_LT(static_cast<size_t>(axis.output_axis), output_rank,
                     ::common::errors::InvalidArgument("mapped output axis is outside output rank"));
    PADDLE_ENFORCE_GT(axis.scale, 0, ::common::errors::InvalidArgument("mapped axis scale must be positive"));
    PADDLE_ENFORCE_GT(axis.tap_count, 0, ::common::errors::InvalidArgument("mapped axis tap count must be positive"));
    PADDLE_ENFORCE_GT(axis.tap_stride, 0, ::common::errors::InvalidArgument("mapped axis tap stride must be positive"));
}

std::vector<int64_t> DenseShape(::pir::Value value) {
    PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                     ::common::errors::InvalidArgument("absent operand has no logical tensor shape"));
    const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(type), true,
                     ::common::errors::InvalidArgument("non-tensor value has no logical tensor shape"));
    auto shape = ::common::vectorize<int64_t>(type.dims());
    for (int64_t extent : shape) {
        PADDLE_ENFORCE_GT(extent, 0,
                         ::common::errors::InvalidArgument("logical shape requires static positive extents"));
    }
    return shape;
}

void ReadBlock(const ::pir::Block & block, LogicalShapeTable * shapes) {
    // Unused external arguments may retain empty optional initializers.
    for (auto argument : block.args()) {
        if (!argument.use_empty() && argument.type().isa<::pir::DenseTensorType>())
            shapes->emplace(argument, ReadLogicalShape(argument));
    }
    for (const auto & entry : block.kwargs()) {
        const auto argument = entry.second;
        if (!argument.use_empty() && argument.type().isa<::pir::DenseTensorType>())
            shapes->emplace(argument, ReadLogicalShape(argument));
    }
    for (const auto & op : block) {
        for (auto result : op.results()) {
            if (result.type().isa<::pir::DenseTensorType>())
                shapes->emplace(result, ReadLogicalShape(result));
        }
        for (const auto & region : op)
            for (const auto & nested : region) ReadBlock(nested, shapes);
    }
}

}  // namespace

ir::Expr SimplifyTileExpr(const ir::Expr & expression) {
    if (const auto constant = FoldConstantTileExpr(expression)) return *constant;
    auto result = ir::ir_utils::IRCopy(expression);
    TileConstantFolder()(&result);
    // Keep the existing arithmetic normalization, but never invoke its
    // logical simplifier: that converts int64 comparisons through double.
    optim::SimplifyNoPureMath(&result);
    TileConstantFolder()(&result);
    return result;
}

ir::Expr IntervalEnd(const AxisInterval & interval) {
    CheckInterval(interval);
    return CheckedArithmetic<ir::Add>(interval.begin, interval.size);
}

ir::Expr RegionIsEmpty(const TensorRegion & region) {
    const auto * flag = region.empty.defined() ? region.empty.As<ir::UIntImm>() : nullptr;
    if (flag && region.empty.type() == common::Bool()) {
        bool all_literal = true;
        for (const auto & axis : region.axes) {
            if (!IsInt64Literal(axis.size)) {
                all_literal = false;
                break;
            }
        }
        if (all_literal) {
            bool empty = flag->value != 0;
            for (const auto & axis : region.axes) {
                // Even an already-empty region must validate every later axis.
                CheckInterval(axis);
                empty |= axis.size.As<ir::IntImm>()->value == 0;
            }
            return ir::Expr(empty);
        }
    }
    ir::Expr empty = region.empty;
    for (const auto & axis : region.axes) {
        CheckInterval(axis);
        empty = ir::Or::Make(empty, ir::EQ::Make(axis.size, Zero()));
    }
    return Fold(empty);
}

AxisInterval IntersectIntervals(const AxisInterval & a, const AxisInterval & b) {
    CheckInterval(a);
    CheckInterval(b);
    if (SamePureTileExpr(a.begin, b.begin) && SamePureTileExpr(a.size, b.size)) return a;
    auto begin = Fold(ir::Max::Make(a.begin, b.begin));
    if (IsTrue(ir::Or::Make(ir::EQ::Make(a.size, Zero()), ir::EQ::Make(b.size, Zero())))) {
        return { begin, Zero() };
    }
    auto end = Fold(ir::Min::Make(IntervalEnd(a), IntervalEnd(b)));
    if (IsTrue(ir::LE::Make(end, begin))) {
        return { begin, Zero() };
    }
    return { begin, Fold(ir::Max::Make(Zero(), CheckedArithmetic<ir::Sub>(end, begin))) };
}

AxisInterval CoverIntervals(const AxisInterval & a, const AxisInterval & b) {
    CheckInterval(a);
    CheckInterval(b);
    if (SamePureTileExpr(a.begin, b.begin) && SamePureTileExpr(a.size, b.size)) return a;
    if (IsTrue(ir::EQ::Make(a.size, Zero()))) {
        return b;
    }
    if (IsTrue(ir::EQ::Make(b.size, Zero()))) {
        return a;
    }
    auto begin = Fold(ir::Min::Make(a.begin, b.begin));
    auto end = Fold(ir::Max::Make(IntervalEnd(a), IntervalEnd(b)));
    auto a_empty = ir::EQ::Make(a.size, Zero());
    auto b_empty = ir::EQ::Make(b.size, Zero());
    return { Choose(a_empty, b.begin, Choose(b_empty, a.begin, begin)),
             Choose(a_empty, b.size, Choose(b_empty, a.size, CheckedArithmetic<ir::Sub>(end, begin))) };
}

namespace {
bool SameRegion(const TensorRegion & a, const TensorRegion & b) {
    if (a.axes.size() != b.axes.size() || !SamePureTileExpr(a.empty, b.empty)) return false;
    for (size_t i = 0; i < a.axes.size(); ++i) {
        if (!SamePureTileExpr(a.axes[i].begin, b.axes[i].begin) ||
            !SamePureTileExpr(a.axes[i].size, b.axes[i].size)) return false;
    }
    return true;
}
}  // namespace

TensorRegion IntersectRegions(const TensorRegion & a, const TensorRegion & b) {
    PADDLE_ENFORCE_EQ(a.axes.size(), b.axes.size(), ::common::errors::InvalidArgument("region intersection rank mismatch"));
    TensorRegion result;
    result.empty = Fold(ir::Or::Make(RegionIsEmpty(a), RegionIsEmpty(b)));
    if (IsTrue(result.empty)) {
        result.axes.assign(a.axes.size(), { Zero(), Zero() });
        return result;
    }
    if (SameRegion(a, b)) return a;
    for (size_t i = 0; i < a.axes.size(); ++i) {
        // The explicit region flag already suppresses every axis together.
        // Repeating it in each size makes the next RegionIsEmpty duplicate
        // the complete cross-axis predicate once per axis and per operation.
        result.axes.push_back(IntersectIntervals(a.axes[i], b.axes[i]));
    }
    return result;
}

TensorRegion CoverRegions(const TensorRegion & a, const TensorRegion & b) {
    PADDLE_ENFORCE_EQ(a.axes.size(), b.axes.size(), ::common::errors::InvalidArgument("region cover rank mismatch"));
    const auto a_empty = RegionIsEmpty(a);
    const auto b_empty = RegionIsEmpty(b);
    if (IsTrue(a_empty)) {
        return b;
    }
    if (IsTrue(b_empty)) {
        return a;
    }
    if (SameRegion(a, b)) return a;
    TensorRegion result;
    result.empty = Fold(ir::And::Make(a_empty, b_empty));
    for (size_t i = 0; i < a.axes.size(); ++i) {
        const auto begin = Fold(ir::Min::Make(a.axes[i].begin, b.axes[i].begin));
        const auto end = Fold(ir::Max::Make(IntervalEnd(a.axes[i]), IntervalEnd(b.axes[i])));
        result.axes.push_back({ Choose(a_empty, b.axes[i].begin, Choose(b_empty, a.axes[i].begin, begin)),
                                Choose(a_empty, b.axes[i].size,
                                       Choose(b_empty, a.axes[i].size, CheckedArithmetic<ir::Sub>(end, begin))) });
    }
    return result;
}

TensorRegion LogicalDomain(const std::vector<int64_t> & full_shape) {
    TensorRegion result;
    for (int64_t extent : full_shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("logical domain extent must be positive"));
        result.axes.push_back({ Zero(), ir::Expr(extent) });
    }
    return result;
}

TensorRegion RequiredInputRegion(const OperandAccess &        access,
                                 const TensorRegion &         output,
                                 const std::vector<int64_t> & input_full_shape) {
    PADDLE_ENFORCE_EQ(access.input_axes.size(), input_full_shape.size(),
                      ::common::errors::InvalidArgument("operand access and logical input rank mismatch"));
    TensorRegion result;
    result.empty = RegionIsEmpty(output);
    if (access.input_axes.empty()) {
        return result;
    }
    std::optional<bool> empty;
    const auto zero = Zero();
    const auto one = ir::Expr(int64_t(1));
    result.axes.reserve(access.input_axes.size());
    for (size_t i = 0; i < access.input_axes.size(); ++i) {
        const auto & axis = access.input_axes[i];
        CheckMappedAxis(axis, output.axes.size());
        PADDLE_ENFORCE_GT(input_full_shape[i], 0,
                          ::common::errors::InvalidArgument("operand logical extent must be positive"));
        if (axis.kind == AxisAccessKind::kBroadcast) {
            PADDLE_ENFORCE_EQ(input_full_shape[i], 1,
                              ::common::errors::InvalidArgument("broadcast access requires a logical singleton"));
        }
        if (!empty.has_value()) {
            // Keep the original extra fold for symbolic predicates, after
            // the first axis's descriptor checks. Simplification need not be
            // idempotent; subsequent axes reuse this same immutable predicate.
            const auto * flag = result.empty.As<ir::UIntImm>();
            empty = flag && result.empty.type() == common::Bool() ? flag->value != 0 : IsTrue(result.empty);
        }
        if (*empty) {
            result.axes.push_back({ zero, zero });
            continue;
        }
        if (axis.kind == AxisAccessKind::kMapped) {
            const auto & source = output.axes[axis.output_axis];
            if (axis.scale == 1 && axis.shift == 0 && axis.tap_count == 1) {
                // The affine identity preserves the interval, including an
                // empty axis. Avoid rebuilding Max(size-1,0)+1 only to guard it.
                result.axes.push_back(source);
                continue;
            }
            const auto scale = ir::Expr(axis.scale);
            const auto begin =
                CheckedArithmetic<ir::Add>(CheckedArithmetic<ir::Mul>(scale, source.begin), ir::Expr(axis.shift));
            // Max prevents even the inactive expression from yielding a negative extent.
            const auto count_minus_one = CheckedArithmetic<ir::Max>(zero, CheckedArithmetic<ir::Sub>(source.size, one));
            const auto size            = CheckedArithmetic<ir::Add>(
                CheckedArithmetic<ir::Add>(
                    CheckedArithmetic<ir::Mul>(scale, count_minus_one),
                    CheckedArithmetic<ir::Mul>(ir::Expr(axis.tap_stride), ir::Expr(axis.tap_count - 1))),
                one);
            result.axes.push_back({ begin, size });
        } else {
            result.axes.push_back(
                { zero, axis.kind == AxisAccessKind::kBroadcast ? one : ir::Expr(input_full_shape[i]) });
        }
        // Symbolic emptiness remains in result.empty; axis fields describe
        // coordinates only when nonempty. Static emptiness skipped arithmetic.
    }
    return result;
}

std::vector<ir::Expr> MapInputPoint(const OperandAccess & access, const std::vector<ir::Expr> & output_point,
                                 const std::vector<ir::Expr> & tap_indices,
                                 const std::vector<ir::Expr> & full_axis_indices) {
    PADDLE_ENFORCE_EQ(tap_indices.size(), access.input_axes.size(),
                     ::common::errors::InvalidArgument("tap coordinates must be input-axis aligned"));
    PADDLE_ENFORCE_EQ(full_axis_indices.size(), access.input_axes.size(),
                     ::common::errors::InvalidArgument("full-read coordinates must be input-axis aligned"));
    std::vector<ir::Expr> result;
    for (size_t i = 0; i < access.input_axes.size(); ++i) {
        const auto & axis = access.input_axes[i];
        CheckMappedAxis(axis, output_point.size());
        if (axis.kind == AxisAccessKind::kMapped) {
            const auto tap = Fold(tap_indices[i]);
            if (const auto * constant = tap.As<ir::IntImm>()) {
                PADDLE_ENFORCE_GE(constant->value, 0, ::common::errors::InvalidArgument("negative tap coordinate"));
                PADDLE_ENFORCE_LT(constant->value, axis.tap_count,
                                 ::common::errors::InvalidArgument("tap coordinate is outside access domain"));
            }
            result.push_back(CheckedArithmetic<ir::Add>(
                CheckedArithmetic<ir::Add>(CheckedArithmetic<ir::Mul>(ir::Expr(axis.scale), output_point[axis.output_axis]),
                                           ir::Expr(axis.shift)),
                CheckedArithmetic<ir::Mul>(ir::Expr(axis.tap_stride), tap)));
        } else {
            result.push_back(axis.kind == AxisAccessKind::kBroadcast ? Zero() : full_axis_indices[i]);
        }
    }
    return result;
}

std::vector<int64_t> ReadLogicalShape(::pir::Value value) {
    const auto shape = DenseShape(value);
    if (const auto * op = value.defining_op()) {
        PADDLE_ENFORCE_EQ(op->HasAttribute("spine.logical_result_shapes"), false,
                         ::common::errors::InvalidArgument(
                             "legacy logical shape metadata is unsupported; regenerate the PIR"));
    }
    return shape;
}

LogicalShapeTable ReadLogicalShapes(const ::pir::Program & program) {
    LogicalShapeTable shapes;
    ReadBlock(*program.block(), &shapes);
    return shapes;
}

void VerifyLogicalShapes(const ::pir::Program & program) { (void)ReadLogicalShapes(program); }

}  // namespace cinn::hlir::framework
