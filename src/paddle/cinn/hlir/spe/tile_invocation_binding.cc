// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <utility>

#include "paddle/cinn/common/ir_util.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/ir/utils/ir_copy.h"
#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::spe {

namespace {

// These value trees retain no mutable Expr nodes. Generic IRCompare performs
// index algebra and omits some type/Var fields, so it is not an exact snapshot
// comparison. Capture and matching never construct or simplify source IR.
struct ExprFacts {
    bool                   defined{ false };
    ir::IrNodeTy           kind{};
    common::Type           type;
    bool                   index{ false };
    uint64_t               value{ 0 };
    std::string            name;
    std::string            tag;
    bool                   reduce_axis{ false };
    bool                   keepdim{ false };
    bool                   symbolic_constant{ false };
    bool                   let_symbol{ false };
    std::vector<ExprFacts> children;
};

std::optional<size_t> FactArity(ir::IrNodeTy kind) {
    switch (kind) {
        case ir::IrNodeTy::IntImm:
        case ir::IrNodeTy::UIntImm:
        case ir::IrNodeTy::FloatImm:
            return 0;
        case ir::IrNodeTy::_Var_:
            return 2;  // Explicit lower/upper metadata.
        case ir::IrNodeTy::Cast:
        case ir::IrNodeTy::Not:
            return 1;
        case ir::IrNodeTy::Select:
            return 3;
        case ir::IrNodeTy::Add:
        case ir::IrNodeTy::Sub:
        case ir::IrNodeTy::Mul:
        case ir::IrNodeTy::Div:
        case ir::IrNodeTy::Mod:
        case ir::IrNodeTy::Min:
        case ir::IrNodeTy::Max:
        case ir::IrNodeTy::EQ:
        case ir::IrNodeTy::NE:
        case ir::IrNodeTy::LT:
        case ir::IrNodeTy::LE:
        case ir::IrNodeTy::GT:
        case ir::IrNodeTy::GE:
        case ir::IrNodeTy::And:
        case ir::IrNodeTy::Or:
            return 2;
        default:
            return std::nullopt;
    }
}

uint64_t ImmediateBits(const ir::Expr & expression) {
    if (const auto * value = expression.As<ir::IntImm>()) {
        return static_cast<uint64_t>(value->value);
    }
    if (const auto * value = expression.As<ir::UIntImm>()) {
        return value->value;
    }
    uint64_t   bits;
    const auto value = expression.As<ir::FloatImm>()->value;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::vector<const ir::Expr *> FactChildren(const ir::Expr & expression) {
    if (const auto * var = expression.As<ir::_Var_>()) {
        // Vars do not have expression operands; bounds are separate metadata.
        if (!var->expr_fields().empty()) {
            return {};
        }
        return { &var->lower_bound, &var->upper_bound };
    }
    const ir::IrNode * node = expression.get();
    return node->expr_fields();
}

bool CaptureExprFacts(const ir::Expr & expression, ExprFacts * facts) {
    facts->defined = expression.defined();
    if (!facts->defined) {
        return true;
    }
    const auto arity = FactArity(expression->node_type());
    if (!arity) {
        return false;
    }
    const auto children = FactChildren(expression);
    if (children.size() != *arity) {
        return false;
    }
    facts->kind  = expression->node_type();
    facts->type  = expression.type();
    facts->index = expression->get_index();
    if (*arity == 0) {
        facts->value = ImmediateBits(expression);
    }
    if (const auto * var = expression.As<ir::_Var_>()) {
        facts->name              = var->name;
        facts->tag               = var->tag;
        facts->reduce_axis       = var->is_reduce_axis;
        facts->keepdim           = var->is_keepdim;
        facts->symbolic_constant = var->is_symbolic_constant;
        facts->let_symbol        = var->is_let_symbol;
    }
    facts->children.resize(children.size());
    for (size_t i = 0; i < children.size(); ++i) {
        if (!CaptureExprFacts(*children[i], &facts->children[i])) {
            return false;
        }
    }
    return true;
}

bool MatchesExprFacts(const ir::Expr & expression, const ExprFacts & facts) {
    if (expression.defined() != facts.defined) {
        return false;
    }
    if (!facts.defined) {
        return true;
    }
    if (expression->node_type() != facts.kind) {
        return false;
    }
    const auto children = FactChildren(expression);
    if (children.size() != facts.children.size() || expression.type() != facts.type ||
        expression->get_index() != facts.index) {
        return false;
    }
    if (children.empty() && ImmediateBits(expression) != facts.value) {
        return false;
    }
    if (const auto * var = expression.As<ir::_Var_>()) {
        if (var->name != facts.name || var->tag != facts.tag || var->is_reduce_axis != facts.reduce_axis ||
            var->is_keepdim != facts.keepdim || var->is_symbolic_constant != facts.symbolic_constant ||
            var->is_let_symbol != facts.let_symbol) {
            return false;
        }
    }
    for (size_t i = 0; i < children.size(); ++i) {
        if (!MatchesExprFacts(*children[i], facts.children[i])) {
            return false;
        }
    }
    return true;
}

bool CaptureExprVector(const std::vector<ir::Expr> & expressions, std::vector<ExprFacts> * facts) {
    facts->resize(expressions.size());
    for (size_t i = 0; i < expressions.size(); ++i) {
        if (!CaptureExprFacts(expressions[i], &(*facts)[i])) {
            return false;
        }
    }
    return true;
}

bool MatchesExprVector(const std::vector<ir::Expr> & expressions, const std::vector<ExprFacts> & facts) {
    if (expressions.size() != facts.size()) {
        return false;
    }
    for (size_t i = 0; i < expressions.size(); ++i) {
        if (!MatchesExprFacts(expressions[i], facts[i])) {
            return false;
        }
    }
    return true;
}

struct RegionFacts {
    ExprFacts                                    empty;
    std::vector<std::pair<ExprFacts, ExprFacts>> axes;
};

bool CaptureRegionFacts(const framework::TensorRegion & region, RegionFacts * facts) {
    if (!CaptureExprFacts(region.empty, &facts->empty)) {
        return false;
    }
    facts->axes.resize(region.axes.size());
    for (size_t i = 0; i < region.axes.size(); ++i) {
        if (!CaptureExprFacts(region.axes[i].begin, &facts->axes[i].first) ||
            !CaptureExprFacts(region.axes[i].size, &facts->axes[i].second)) {
            return false;
        }
    }
    return true;
}

bool MatchesRegionFacts(const framework::TensorRegion & region, const RegionFacts & facts) {
    if (region.axes.size() != facts.axes.size() || !MatchesExprFacts(region.empty, facts.empty)) {
        return false;
    }
    for (size_t i = 0; i < region.axes.size(); ++i) {
        if (!MatchesExprFacts(region.axes[i].begin, facts.axes[i].first) ||
            !MatchesExprFacts(region.axes[i].size, facts.axes[i].second)) {
            return false;
        }
    }
    return true;
}

struct StorageFacts {
    // Strong handles prevent identity address reuse. Mutable backing fields
    // have independent snapshots below; these handles never certify contents.
    ir::Tensor             tensor;
    ir::Buffer             buffer;
    common::Type           tensor_type;
    Residency              residency;
    std::vector<ExprFacts> tensor_shape;
    std::vector<ExprFacts> buffer_strides;
    std::vector<ExprFacts> origin;
    std::vector<ExprFacts> strides_elements;
    std::vector<int64_t>   capacity_shape;
    RegionFacts            logical_domain;
    RegionFacts            available_region;
};

bool CaptureStorageFacts(const TileStorageView & storage, StorageFacts * facts) {
    facts->tensor         = storage.tensor;
    facts->buffer         = storage.tensor->buffer;
    facts->tensor_type    = storage.tensor->type();
    facts->residency      = storage.residency;
    facts->capacity_shape = storage.capacity_shape;
    return CaptureExprVector(storage.tensor->shape, &facts->tensor_shape) &&
           (!facts->buffer.defined() || CaptureExprVector(facts->buffer->strides, &facts->buffer_strides)) &&
           CaptureExprVector(storage.origin, &facts->origin) &&
           CaptureExprVector(storage.strides_elements, &facts->strides_elements) &&
           CaptureRegionFacts(storage.logical_domain, &facts->logical_domain) &&
           CaptureRegionFacts(storage.available_region, &facts->available_region);
}

bool MatchesStorageFacts(const TileStorageView & storage, const StorageFacts & facts) {
    if (!storage.tensor.defined() || storage.tensor.get() != facts.tensor.get() ||
        storage.tensor->buffer.get() != facts.buffer.get() || storage.tensor->type() != facts.tensor_type ||
        storage.residency != facts.residency || storage.capacity_shape != facts.capacity_shape) {
        return false;
    }
    return MatchesExprVector(storage.tensor->shape, facts.tensor_shape) &&
           (!storage.tensor->buffer.defined() ||
            MatchesExprVector(storage.tensor->buffer->strides, facts.buffer_strides)) &&
           MatchesExprVector(storage.origin, facts.origin) &&
           MatchesExprVector(storage.strides_elements, facts.strides_elements) &&
           MatchesRegionFacts(storage.logical_domain, facts.logical_domain) &&
           MatchesRegionFacts(storage.available_region, facts.available_region);
}

struct OutputFacts {
    StorageFacts               storage;
    std::vector<StorageFacts>  copy_destinations;
    RegionFacts                iteration_region;
    RegionFacts                defined_region;
    std::optional<RegionFacts> owned_region;
};

bool CaptureOutputFacts(const TileOutput & output, OutputFacts * facts) {
    if (output.owned_region) {
        facts->owned_region.emplace();
        if (!CaptureRegionFacts(*output.owned_region, &*facts->owned_region)) {
            return false;
        }
    }
    facts->copy_destinations.resize(output.copy_destinations.size());
    for (size_t i = 0; i < output.copy_destinations.size(); ++i) {
        if (!CaptureStorageFacts(output.copy_destinations[i], &facts->copy_destinations[i])) {
            return false;
        }
    }
    return CaptureStorageFacts(output.storage, &facts->storage) &&
           CaptureRegionFacts(output.iteration_region, &facts->iteration_region) &&
           CaptureRegionFacts(output.defined_region, &facts->defined_region);
}

bool MatchesOutputFacts(const TileOutput & output, const OutputFacts & facts) {
    if (output.copy_destinations.size() != facts.copy_destinations.size()) {
        return false;
    }
    for (size_t i = 0; i < output.copy_destinations.size(); ++i) {
        if (!MatchesStorageFacts(output.copy_destinations[i], facts.copy_destinations[i])) {
            return false;
        }
    }
    return output.owned_region.has_value() == facts.owned_region.has_value() &&
           (!output.owned_region || MatchesRegionFacts(*output.owned_region, *facts.owned_region)) &&
           MatchesStorageFacts(output.storage, facts.storage) &&
           MatchesRegionFacts(output.iteration_region, facts.iteration_region) &&
           MatchesRegionFacts(output.defined_region, facts.defined_region);
}

bool MatchesAccess(const framework::OperandAccess & access, const framework::OperandAccess & saved) {
    if (access.access_id != saved.access_id || access.operand_index != saved.operand_index ||
        access.output_index != saved.output_index || access.input_axes.size() != saved.input_axes.size()) {
        return false;
    }
    for (size_t i = 0; i < access.input_axes.size(); ++i) {
        const auto & axis   = access.input_axes[i];
        const auto & before = saved.input_axes[i];
        if (axis.kind != before.kind || axis.output_axis != before.output_axis || axis.scale != before.scale ||
            axis.shift != before.shift || axis.tap_count != before.tap_count || axis.tap_stride != before.tap_stride) {
            return false;
        }
    }
    return true;
}

struct OperandFacts {
    uint32_t                              operand_index;
    OperandSlotKind                       kind;
    std::optional<StorageFacts>           storage;
    std::vector<StorageFacts>             copy_sources;
    std::vector<framework::OperandAccess> accesses;
};

bool MatchesOperandFacts(const LoweringOperand & operand, const OperandFacts & facts) {
    if (operand.operand_index != facts.operand_index || operand.kind != facts.kind ||
        operand.tensor.has_value() != facts.storage.has_value() || operand.accesses.size() != facts.accesses.size() ||
        operand.copy_sources.size() != facts.copy_sources.size()) {
        return false;
    }
    if (operand.tensor && !MatchesStorageFacts(*operand.tensor, *facts.storage)) {
        return false;
    }
    for (size_t i = 0; i < operand.copy_sources.size(); ++i) {
        if (!MatchesStorageFacts(operand.copy_sources[i], facts.copy_sources[i])) return false;
    }
    for (size_t i = 0; i < operand.accesses.size(); ++i) {
        if (!MatchesAccess(operand.accesses[i], facts.accesses[i])) {
            return false;
        }
    }
    return true;
}

struct InvocationFacts {
    bool                      legacy_access;
    std::string               legacy_reason;
    std::vector<OperandFacts> operands;
    std::vector<OutputFacts>  outputs;
};

std::optional<InvocationFacts> CaptureInvocationFacts(const OpTileInvocation & invocation) {
    InvocationFacts facts;
    facts.legacy_access = invocation.legacy_access;
    facts.legacy_reason = invocation.legacy_reason;
    facts.operands.resize(invocation.operands.size());
    for (size_t i = 0; i < invocation.operands.size(); ++i) {
        const auto & operand = invocation.operands[i];
        auto &       saved   = facts.operands[i];
        saved.operand_index  = operand.operand_index;
        saved.kind           = operand.kind;
        saved.accesses       = operand.accesses;
        saved.copy_sources.resize(operand.copy_sources.size());
        for (size_t j = 0; j < operand.copy_sources.size(); ++j) {
            if (!CaptureStorageFacts(operand.copy_sources[j], &saved.copy_sources[j])) return std::nullopt;
        }
        if (operand.tensor) {
            saved.storage.emplace();
            if (!CaptureStorageFacts(*operand.tensor, &*saved.storage)) {
                return std::nullopt;
            }
        }
    }
    facts.outputs.resize(invocation.outputs.size());
    for (size_t i = 0; i < invocation.outputs.size(); ++i) {
        if (!CaptureOutputFacts(invocation.outputs[i], &facts.outputs[i])) {
            return std::nullopt;
        }
    }
    return facts;
}

}  // namespace

// Created only by VerifyInvocationCoverage after proving the whole invocation.
// Exact raw facts avoid rebuilding already-proved predicates at each use.
// Unsupported initial fact syntax retains the complete old guard comparison;
// an exact certificate never downgrades after a binding changes. Certificates
// are local to the same frozen lowering/shape-constraint context.
struct TileInvocationCoverage {
    const ::pir::Operation * op{ nullptr };
    std::vector<ir::Expr> output_guards;
    std::unordered_map<uint32_t, ir::Expr> access_guards;
    std::vector<ir::Var> indices;
    std::vector<int64_t> extents;
    std::optional<InvocationFacts> facts;
    // Static physical leaves stay certified even when unrelated invocation
    // expressions require the original guard-based fallback.
    std::vector<std::vector<StorageFacts>> copy_source_facts;
    std::vector<std::optional<StorageFacts>> segmented_logical_facts;
    std::vector<std::vector<StorageFacts>> copy_destination_facts;
    std::vector<std::optional<StorageFacts>> segmented_output_logical_facts;
};

namespace {

ir::Expr Fold(const ir::Expr & expression) {
    return framework::SimplifyTileExpr(expression);
}

ir::Expr Both(const ir::Expr & a, const ir::Expr & b) {
    return Fold(ir::And::Make(a, b));
}

// Inclusive integer ranges are local proof facts. No floating point or the
// general int32 symbolic analyzer participates in storage safety decisions.
struct IntegerRange {
    int64_t low;
    int64_t high;
};
using IntegerRanges = std::map<std::string, IntegerRange>;
enum class Truth { kFalse, kTrue, kUnknown };

std::optional<IntegerRange> CheckedRange(__int128 low, __int128 high) {
    if (low < std::numeric_limits<int64_t>::min() || high > std::numeric_limits<int64_t>::max()) {
        return std::nullopt;
    }
    return IntegerRange{ static_cast<int64_t>(low), static_cast<int64_t>(high) };
}

Truth BoundTruth(const ir::Expr & expression, const IntegerRanges & ranges);
std::optional<IntegerRange> BoundInteger(const ir::Expr & expression, const IntegerRanges & ranges);

std::optional<IntegerRange> BoundIntegerUnchecked(const ir::Expr & expression, const IntegerRanges & ranges) {
    if (const auto * value = expression.As<ir::IntImm>()) return IntegerRange{ value->value, value->value };
    if (const auto * value = expression.As<ir::UIntImm>()) {
        if (value->value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return std::nullopt;
        const auto integer = static_cast<int64_t>(value->value);
        return IntegerRange{ integer, integer };
    }
    if (const auto * var = expression.As<ir::_Var_>()) {
        const auto found = ranges.find(var->name);
        return found == ranges.end() ? std::nullopt : std::optional<IntegerRange>(found->second);
    }
    if (const auto * cast = expression.As<ir::Cast>()) {
        const auto value = BoundInteger(cast->v(), ranges);
        if (!value || !cast->type().is_int() || !cast->type().is_scalar()) return std::nullopt;
        const auto bits = cast->type().bits();
        if (bits == 64) return value;
        const int64_t maximum = (int64_t(1) << (bits - 1)) - 1;
        return value->low >= -maximum - 1 && value->high <= maximum ? value : std::nullopt;
    }
    if (const auto * select = expression.As<ir::Select>()) {
        const auto condition = BoundTruth(select->condition, ranges);
        if (condition == Truth::kTrue) return BoundInteger(select->true_value, ranges);
        if (condition == Truth::kFalse) return BoundInteger(select->false_value, ranges);
        const auto yes = BoundInteger(select->true_value, ranges);
        const auto no = BoundInteger(select->false_value, ranges);
        if (!yes || !no) return std::nullopt;
        return IntegerRange{ std::min(yes->low, no->low), std::max(yes->high, no->high) };
    }
    const auto fields = expression->expr_fields();
    if (fields.size() != 2) return std::nullopt;
    const auto a = BoundInteger(*fields[0], ranges);
    const auto b = BoundInteger(*fields[1], ranges);
    if (!a || !b) return std::nullopt;
    const __int128 al = a->low, ah = a->high, bl = b->low, bh = b->high;
    if (expression.As<ir::Add>()) return CheckedRange(al + bl, ah + bh);
    if (expression.As<ir::Sub>()) return CheckedRange(al - bh, ah - bl);
    if (expression.As<ir::Mul>()) {
        return CheckedRange(std::min({ al * bl, al * bh, ah * bl, ah * bh }),
                            std::max({ al * bl, al * bh, ah * bl, ah * bh }));
    }
    if (expression.As<ir::Min>()) return IntegerRange{ std::min(a->low, b->low), std::min(a->high, b->high) };
    if (expression.As<ir::Max>()) return IntegerRange{ std::max(a->low, b->low), std::max(a->high, b->high) };
    if (expression.As<ir::Div>()) {
        if (bl <= 0 && bh >= 0) return std::nullopt;
        return CheckedRange(std::min({ al / bl, al / bh, ah / bl, ah / bh }),
                            std::max({ al / bl, al / bh, ah / bl, ah / bh }));
    }
    if (expression.As<ir::Mod>()) {
        if (bl != bh || bl <= 0) return std::nullopt;
        if (al / bl == ah / bl) return CheckedRange(al % bl, ah % bl);
        return CheckedRange(al >= 0 ? 0 : -(bl - 1), ah <= 0 ? 0 : bl - 1);
    }
    return std::nullopt;
}

std::optional<IntegerRange> BoundInteger(const ir::Expr & expression, const IntegerRanges & ranges) {
    const auto value = BoundIntegerUnchecked(expression, ranges);
    if (!value || !expression.type().is_integer() || !expression.type().is_scalar()) return std::nullopt;
    const auto bits = expression.type().bits();
    if (expression.type().is_int() && bits < 64) {
        const int64_t maximum = (int64_t(1) << (bits - 1)) - 1;
        if (value->low < -maximum - 1 || value->high > maximum) return std::nullopt;
    }
    if (expression.type().is_uint() && value->low < 0) return std::nullopt;
    return value;
}

// Cancel repeated affine terms before comparing interval endpoints. This
// proves relations such as ordinal + 1 > ordinal without splitting every
// coordinate; nonlinear terms are opaque and retain conservative ranges.
struct AffineTerm {
    ir::Expr expression;
    int64_t coefficient;
};

bool AddAffineTerms(const ir::Expr & expression, int64_t coefficient, std::vector<AffineTerm> * terms) {
    if (const auto * add = expression.As<ir::Add>()) {
        return AddAffineTerms(add->a(), coefficient, terms) && AddAffineTerms(add->b(), coefficient, terms);
    }
    if (const auto * sub = expression.As<ir::Sub>()) {
        int64_t negative;
        if (__builtin_sub_overflow(int64_t(0), coefficient, &negative)) return false;
        return AddAffineTerms(sub->a(), coefficient, terms) && AddAffineTerms(sub->b(), negative, terms);
    }
    if (const auto * mul = expression.As<ir::Mul>()) {
        const auto * constant = mul->a().As<ir::IntImm>();
        const auto * other = &mul->b();
        if (!constant) {
            constant = mul->b().As<ir::IntImm>();
            other = &mul->a();
        }
        if (constant) {
            int64_t product;
            if (__builtin_mul_overflow(coefficient, constant->value, &product)) return false;
            return AddAffineTerms(*other, product, terms);
        }
    }
    for (auto & term : *terms) {
        if (ir::ir_utils::IRCompare(expression, term.expression)) {
            return !__builtin_add_overflow(term.coefficient, coefficient, &term.coefficient);
        }
    }
    terms->push_back({ expression, coefficient });
    return true;
}

std::optional<IntegerRange> DifferenceRange(const ir::Expr & lhs, const ir::Expr & rhs,
                                            const IntegerRanges & ranges) {
    std::vector<AffineTerm> terms;
    if (!AddAffineTerms(lhs, 1, &terms) || !AddAffineTerms(rhs, -1, &terms)) return std::nullopt;
    __int128 low = 0, high = 0;
    for (const auto & term : terms) {
        if (term.coefficient == 0) continue;
        const auto range = BoundInteger(term.expression, ranges);
        if (!range) return std::nullopt;
        const __int128 a = static_cast<__int128>(term.coefficient) * range->low;
        const __int128 b = static_cast<__int128>(term.coefficient) * range->high;
        low += std::min(a, b);
        high += std::max(a, b);
        if (!CheckedRange(low, high)) return std::nullopt;
    }
    return CheckedRange(low, high);
}

Truth BoundTruth(const ir::Expr & expression, const IntegerRanges & ranges) {
    if (const auto * value = expression.As<ir::UIntImm>()) return value->value ? Truth::kTrue : Truth::kFalse;
    if (const auto * negation = expression.As<ir::Not>()) {
        const auto value = BoundTruth(negation->v(), ranges);
        return value == Truth::kUnknown ? value : value == Truth::kTrue ? Truth::kFalse : Truth::kTrue;
    }
    if (const auto * conjunction = expression.As<ir::And>()) {
        const auto a = BoundTruth(conjunction->a(), ranges);
        if (a == Truth::kFalse) return a;
        const auto b = BoundTruth(conjunction->b(), ranges);
        if (b == Truth::kFalse) return b;
        return a == Truth::kTrue && b == Truth::kTrue ? Truth::kTrue : Truth::kUnknown;
    }
    if (const auto * disjunction = expression.As<ir::Or>()) {
        const auto a = BoundTruth(disjunction->a(), ranges);
        if (a == Truth::kTrue) return a;
        const auto b = BoundTruth(disjunction->b(), ranges);
        if (b == Truth::kTrue) return b;
        return a == Truth::kFalse && b == Truth::kFalse ? Truth::kFalse : Truth::kUnknown;
    }
    const auto fields = expression->expr_fields();
    if (fields.size() != 2) return Truth::kUnknown;
    const auto a = BoundInteger(*fields[0], ranges);
    const auto b = BoundInteger(*fields[1], ranges);
    if (!a || !b) return Truth::kUnknown;
    auto difference = DifferenceRange(*fields[0], *fields[1], ranges);
    const __int128 low = difference ? difference->low : static_cast<__int128>(a->low) - b->high;
    const __int128 high = difference ? difference->high : static_cast<__int128>(a->high) - b->low;
    if (expression.As<ir::LE>()) return high <= 0 ? Truth::kTrue : low > 0 ? Truth::kFalse : Truth::kUnknown;
    if (expression.As<ir::LT>()) return high < 0 ? Truth::kTrue : low >= 0 ? Truth::kFalse : Truth::kUnknown;
    if (expression.As<ir::GE>()) return low >= 0 ? Truth::kTrue : high < 0 ? Truth::kFalse : Truth::kUnknown;
    if (expression.As<ir::GT>()) return low > 0 ? Truth::kTrue : high <= 0 ? Truth::kFalse : Truth::kUnknown;
    if (expression.As<ir::EQ>()) {
        return low == 0 && high == 0 ? Truth::kTrue : low > 0 || high < 0 ? Truth::kFalse : Truth::kUnknown;
    }
    if (expression.As<ir::NE>()) {
        return low > 0 || high < 0 ? Truth::kTrue : low == 0 && high == 0 ? Truth::kFalse : Truth::kUnknown;
    }
    return Truth::kUnknown;
}

using PredicateVariables = std::map<std::string, const ir::_Var_ *>;

void CollectPredicateVariables(const ir::Expr & expression, PredicateVariables * variables) {
    if (const auto * var = expression.As<ir::_Var_>()) {
        const auto inserted = variables->emplace(var->name, var);
        if (!inserted.second) {
            const auto * prior = inserted.first->second;
            const auto same_bound = [](const ir::Expr & a, const ir::Expr & b) {
                return (!a.defined() && !b.defined()) ||
                       (a.defined() && b.defined() && ir::ir_utils::IRCompare(a, b));
            };
            PADDLE_ENFORCE_EQ(prior->type() == var->type() && prior->tag == var->tag &&
                                  same_bound(prior->lower_bound, var->lower_bound) &&
                                  same_bound(prior->upper_bound, var->upper_bound), true,
                              ::common::errors::InvalidArgument("block predicate has conflicting ordinal bounds"));
        }
        return;
    }
    for (const auto * field : expression->expr_fields()) {
        if (field->defined()) CollectPredicateVariables(*field, variables);
    }
}

void ProveIntegerBox(const ir::Expr & predicate, IntegerRanges * ranges) {
    // Independent conjuncts are proved independently, so H/W/C loops do not
    // induce a Cartesian per-point proof. Splitting only refines undecided
    // intervals (normally the clipped tail of a block).
    if (const auto * conjunction = predicate.As<ir::And>()) {
        ProveIntegerBox(conjunction->a(), ranges);
        ProveIntegerBox(conjunction->b(), ranges);
        return;
    }
    if (const auto * disjunction = predicate.As<ir::Or>()) {
        if (BoundTruth(disjunction->a(), *ranges) == Truth::kFalse) {
            ProveIntegerBox(disjunction->b(), ranges);
            return;
        }
        if (BoundTruth(disjunction->b(), *ranges) == Truth::kFalse) {
            ProveIntegerBox(disjunction->a(), ranges);
            return;
        }
    }
    const auto truth = BoundTruth(predicate, *ranges);
    if (truth == Truth::kTrue) return;
    PADDLE_ENFORCE_NE(truth == Truth::kFalse, true,
                      ::common::errors::InvalidArgument("InsufficientDefinedRegion: block predicate is false"));
    PredicateVariables variables;
    CollectPredicateVariables(predicate, &variables);
    auto split = ranges->end();
    __int128 widest = 0;
    for (const auto & item : variables) {
        auto found = ranges->find(item.first);
        if (found == ranges->end()) continue;
        const __int128 width = static_cast<__int128>(found->second.high) - found->second.low;
        if (width > widest) {
            split = found;
            widest = width;
        }
    }
    PADDLE_ENFORCE_NE(split, ranges->end(),
                      ::common::errors::InvalidArgument("InsufficientDefinedRegion: block predicate is unproved"));
    const auto original = split->second;
    const int64_t midpoint = static_cast<int64_t>(static_cast<__int128>(original.low) + widest / 2);
    split->second.high = midpoint;
    ProveIntegerBox(predicate, ranges);
    split->second = { midpoint + 1, original.high };
    ProveIntegerBox(predicate, ranges);
    split->second = original;
}

void ProveBlockPredicate(const ir::Expr & predicate, const TileInvocationCoverage & coverage) {
    PADDLE_ENFORCE_EQ(predicate.defined() && predicate.type().is_bool(), true,
                      ::common::errors::InvalidArgument("block coverage requires a defined boolean predicate"));
    PredicateVariables variables;
    CollectPredicateVariables(predicate, &variables);
    std::map<const ir::_Var_ *, ir::Expr> substitutions;
    for (const auto & item : variables) {
        const auto grid = std::find_if(coverage.indices.begin(), coverage.indices.end(),
                                       [&](const ir::Var & index) { return index->name == item.first; });
        if (grid != coverage.indices.end()) {
            PADDLE_ENFORCE_EQ(IsTileOutputOrdinal(*item.second), false,
                              ::common::errors::InvalidArgument("output ordinal aliases a frozen grid variable"));
            continue;
        }
        PADDLE_ENFORCE_EQ(IsTileOutputOrdinal(*item.second) && item.second->lower_bound.defined() &&
                              item.second->upper_bound.defined(), true,
                          ::common::errors::InvalidArgument("UnboundedBlockCoordinate: block requires a certified ordinal"));
    }
    const auto instantiate = [&](const ir::Expr & expression) {
        auto result = ir::ir_utils::IRCopy(expression);
        common::Substitute(&result, substitutions);
        return Fold(result);
    };
    std::function<void(size_t)> visit = [&](size_t axis) {
        if (axis != coverage.indices.size()) {
            for (int64_t coordinate = 0; coordinate < coverage.extents[axis]; ++coordinate) {
                substitutions[coverage.indices[axis].get()] = ir::Expr(coordinate);
                visit(axis + 1);
            }
            return;
        }
        IntegerRanges ranges;
        for (const auto & item : variables) {
            if (!IsTileOutputOrdinal(*item.second)) continue;
            const auto lower = instantiate(item.second->lower_bound);
            const auto upper = instantiate(item.second->upper_bound);
            const auto * lo = lower.As<ir::IntImm>();
            const auto * hi = upper.As<ir::IntImm>();
            PADDLE_ENFORCE_EQ(lo != nullptr && hi != nullptr, true,
                              ::common::errors::InvalidArgument("UnboundedBlockCoordinate: ordinal bounds must be static on the frozen grid"));
            PADDLE_ENFORCE_GE(lo->value, 0,
                              ::common::errors::InvalidArgument("InvalidBlockCoordinateBounds: negative ordinal bound"));
            PADDLE_ENFORCE_GE(hi->value, lo->value,
                              ::common::errors::InvalidArgument("InvalidBlockCoordinateBounds: inverted ordinal bounds"));
            if (hi->value == lo->value) return;  // The enclosing loop has no call.
            ranges.emplace(item.first, IntegerRange{ lo->value, hi->value - 1 });
        }
        ProveIntegerBox(instantiate(predicate), &ranges);
    };
    visit(0);
}


ir::Expr OutputGuard(const TileOutput & output) {
    auto guard = Both(output.storage.Validate(), output.storage.Contains(output.iteration_region));
    guard = Both(guard, RegionContains(output.iteration_region, output.defined_region));
    guard = Both(guard, RegionContains(output.storage.available_region, output.defined_region));
    guard = Both(guard, RegionContains(output.defined_region, output.storage.available_region));
    if (output.owned_region) {
        guard = Both(guard, RegionContains(*output.owned_region, output.defined_region));
        guard = Both(guard, RegionContains(output.defined_region, *output.owned_region));
    }
    return guard;
}

ir::Expr AccessGuard(const OpTileInvocation & invocation, uint32_t slot, uint32_t access_id) {
    const auto & operand = RequireTensorOperand(invocation, slot);
    const auto & access = RequireOperandAccess(operand, access_id);
    const auto & output = RequireOutput(invocation, access.output_index);
    std::vector<int64_t> shape;
    for (const auto & axis : operand.tensor->logical_domain.axes) {
        const auto extent = Fold(axis.size);
        PADDLE_ENFORCE_EQ(extent.is_constant(), true,
                          ::common::errors::InvalidArgument("bound logical shape must be static"));
        shape.push_back(extent.as_int64());
    }
    const auto requested = framework::RequiredInputRegion(access, output.iteration_region, shape);
    const auto semantic = framework::IntersectRegions(requested, operand.tensor->logical_domain);
    return operand.tensor->RequireAvailableRegion(semantic);
}

// A true Boolean bound alone can hide an invalid arithmetic branch: the
// constant folder evaluates BOTH And/Or operands. Fast acceptance must retain
// the old per-point overflow, divisor and unresolved-symbol checks. This is a
// conservative eligibility check; uncertainty keeps the existing grid replay.
bool GridArithmeticIsDefined(const ir::Expr & expression, const IntegerRanges & ranges) {
    if (expression.type().is_bool()) {
        if (expression.As<ir::UIntImm>()) {
            return true;
        }
        if (!expression.As<ir::And>() && !expression.As<ir::Or>() && !expression.As<ir::Not>() &&
            !expression.As<ir::EQ>() && !expression.As<ir::NE>() && !expression.As<ir::LT>() &&
            !expression.As<ir::LE>() && !expression.As<ir::GT>() && !expression.As<ir::GE>()) {
            return false;
        }
    } else if (!BoundInteger(expression, ranges)) {
        return false;
    }
    if (expression.As<ir::_Var_>()) {
        return true;  // Bounds metadata is not evaluated by Substitute.
    }
    for (const auto * field : expression->expr_fields()) {
        if (field->defined() && !GridArithmeticIsDefined(*field, ranges)) {
            return false;
        }
    }
    return true;
}

void ProveOnGrid(const ir::Expr & predicate, const std::vector<ir::Var> & indices,
                 const std::vector<int64_t> & extents) {
    const auto guard = Fold(predicate);
    if (const auto * constant = guard.As<ir::UIntImm>()) {
        PADDLE_ENFORCE_NE(constant->value, 0,
                          ::common::errors::InvalidArgument("InsufficientDefinedRegion: invalid bound invocation"));
        return;
    }
    IntegerRanges grid_ranges;
    bool          distinct_indices = true;
    for (size_t axis = 0; axis < indices.size(); ++axis) {
        distinct_indices &= grid_ranges.emplace(indices[axis]->name, IntegerRange{ 0, extents[axis] - 1 }).second;
    }
    // Prove the complete frozen box without copying an expression per tile.
    // Only a defined, true proof returns early; false/unknown retain the exact
    // existing replay, including its diagnostics and empty-grid semantics.
    if (distinct_indices && BoundTruth(guard, grid_ranges) == Truth::kTrue &&
        GridArithmeticIsDefined(guard, grid_ranges)) {
        return;
    }
    std::map<const ir::_Var_ *, ir::Expr> substitutions;
    std::function<void(size_t)> visit = [&](size_t axis) {
        if (axis != indices.size()) {
            for (int64_t coordinate = 0; coordinate < extents[axis]; ++coordinate) {
                substitutions[indices[axis].get()] = ir::Expr(coordinate);
                visit(axis + 1);
            }
            return;
        }
        auto instantiated = ir::ir_utils::IRCopy(guard);
        common::Substitute(&instantiated, substitutions);
        instantiated = Fold(instantiated);
        const auto * result = instantiated.As<ir::UIntImm>();
        PADDLE_ENFORCE_EQ(result != nullptr && result->value != 0, true,
                          ::common::errors::InvalidArgument(
                              "InsufficientDefinedRegion: frozen tile does not prove bound storage/access predicate"));
    };
    visit(0);
}

const TileInvocationCoverage & RequireCoverage(const OpTileInvocation & invocation) {
    PADDLE_ENFORCE_EQ(static_cast<bool>(invocation.coverage), true,
                      ::common::errors::InvalidArgument("tile invocation has no bound coverage proof"));
    PADDLE_ENFORCE_EQ(invocation.coverage->op, invocation.op,
                      ::common::errors::InvalidArgument("tile coverage belongs to a different operation"));
    if (const auto & facts = invocation.coverage->facts) {
        PADDLE_ENFORCE_EQ(invocation.operands.size() == facts->operands.size() &&
                              invocation.outputs.size() == facts->outputs.size() &&
                              invocation.op->num_operands() == facts->operands.size() &&
                              invocation.op->num_results() == facts->outputs.size() &&
                              invocation.legacy_access == facts->legacy_access &&
                              invocation.legacy_reason == facts->legacy_reason, true,
                          ::common::errors::InvalidArgument("invocation identity changed after coverage verification"));
    }
    return *invocation.coverage;
}

void VerifyOutputCoverage(const OpTileInvocation & invocation, uint32_t output_index) {
    const auto & coverage = RequireCoverage(invocation);
    const auto & output = RequireOutput(invocation, output_index);
    PADDLE_ENFORCE_LT(output_index, coverage.output_guards.size(),
                      ::common::errors::InvalidArgument("output has no bound coverage proof"));
    PADDLE_ENFORCE_LT(output_index, coverage.copy_destination_facts.size(),
                      ::common::errors::InvalidArgument("output has no segmented binding proof"));
    const auto & logical = coverage.segmented_output_logical_facts[output_index];
    if (logical) {
        PADDLE_ENFORCE_EQ(MatchesStorageFacts(output.storage, *logical), true,
                          ::common::errors::InvalidArgument("segmented logical output changed after coverage verification"));
    }
    const auto & saved = coverage.copy_destination_facts[output_index];
    PADDLE_ENFORCE_EQ(output.copy_destinations.size(), saved.size(),
                      ::common::errors::InvalidArgument("segmented destination count changed after coverage verification"));
    for (size_t i = 0; i < saved.size(); ++i) {
        PADDLE_ENFORCE_EQ(MatchesStorageFacts(output.copy_destinations[i], saved[i]), true,
                          ::common::errors::InvalidArgument("segmented destination changed after coverage verification"));
    }
    const bool unchanged = coverage.facts
                               ? MatchesOutputFacts(output, coverage.facts->outputs[output_index])
                               : ir::ir_utils::IRCompare(OutputGuard(output), coverage.output_guards[output_index]);
    PADDLE_ENFORCE_EQ(unchanged, true,
                      ::common::errors::InvalidArgument("output binding changed after coverage verification"));
}

}  // namespace

void VerifyInvocationCoverage(OpTileInvocation * invocation, const std::vector<ir::Var> & indices,
                              const std::vector<int64_t> & extents) {
    PADDLE_ENFORCE_NOT_NULL(invocation, ::common::errors::InvalidArgument("null tile invocation"));
    VerifyOpTileInvocation(*invocation);
    PADDLE_ENFORCE_EQ(indices.size(), extents.size(),
                      ::common::errors::InvalidArgument("tile proof grid rank mismatch"));
    for (size_t axis = 0; axis < extents.size(); ++axis) {
        PADDLE_ENFORCE_GT(extents[axis], 0,
                          ::common::errors::InvalidArgument("tile proof grid extent must be positive"));
        for (size_t previous = 0; previous < axis; ++previous) {
            PADDLE_ENFORCE_NE(indices[previous]->name, indices[axis]->name,
                              ::common::errors::InvalidArgument("tile proof grid variables must be distinct"));
        }
    }
    auto proof = std::make_shared<TileInvocationCoverage>();
    proof->op = invocation->op;
    for (const auto & index : indices) proof->indices.emplace_back(index->name, index->type());
    proof->extents = extents;
    const auto static_region_elements = [&](const framework::TensorRegion & region) {
        int64_t total = 1;
        for (const auto & axis : region.axes) {
            const auto size = Fold(axis.size);
            PADDLE_ENFORCE_EQ(size.is_constant() && size.as_int64() > 0, true,
                              ::common::errors::InvalidArgument("segmented rectangles must be static and positive"));
            PADDLE_ENFORCE_LE(total, std::numeric_limits<int64_t>::max() / size.as_int64(),
                              ::common::errors::InvalidArgument("segmented rectangle volume overflow"));
            total *= size.as_int64();
        }
        return total;
    };
    for (uint32_t output_idx = 0; output_idx < invocation->outputs.size(); ++output_idx) {
        const auto & output = invocation->outputs[output_idx];
        const auto   guard  = OutputGuard(output);
        ProveOnGrid(guard, indices, extents);
        proof->output_guards.push_back(ir::ir_utils::IRCopy(guard));
        if (!output.copy_destinations.empty()) {
            PADDLE_ENFORCE_EQ(SupportsSegmentedTileCopyOutput(*invocation->op, output_idx), true,
                              ::common::errors::InvalidArgument("unsupported segmented output"));
            const auto & domain   = output.storage.logical_domain;
            const auto   expected = static_region_elements(domain);
            int64_t      covered  = 0;
            for (size_t i = 0; i < output.copy_destinations.size(); ++i) {
                const auto & piece = output.copy_destinations[i];
                ProveOnGrid(piece.Validate(), indices, extents);
                ProveOnGrid(RegionContains(domain, piece.available_region), indices, extents);
                ProveOnGrid(RegionContains(piece.available_region, piece.StorageRegion()), indices, extents);
                ProveOnGrid(RegionContains(piece.StorageRegion(), piece.available_region), indices, extents);
                PADDLE_ENFORCE_EQ(piece.tensor->type() == output.storage.tensor->type(), true,
                                  ::common::errors::InvalidArgument("segmented output dtype mismatch"));
                const auto volume = static_region_elements(piece.available_region);
                PADDLE_ENFORCE_LE(volume, expected - covered,
                                  ::common::errors::InvalidArgument("segmented output rectangles exceed the output"));
                covered += volume;
                for (size_t j = 0; j < i; ++j) {
                    ProveOnGrid(framework::RegionIsEmpty(framework::IntersectRegions(
                                    piece.available_region, output.copy_destinations[j].available_region)),
                                indices, extents);
                }
            }
            PADDLE_ENFORCE_EQ(covered, expected,
                              ::common::errors::InvalidArgument("segmented output rectangles leave an output hole"));
        }
    }
    for (const auto & operand : invocation->operands) {
        if (!operand.tensor) {
            PADDLE_ENFORCE_EQ(operand.copy_sources.empty(), true,
                              ::common::errors::InvalidArgument("non-tensor operand cannot carry segmented sources"));
            continue;
        }
        ProveOnGrid(operand.tensor->Validate(), indices, extents);
        if (!operand.copy_sources.empty()) {
            const bool output_in_tcm = invocation->outputs.size() == 1 &&
                                       invocation->outputs.front().storage.residency == Residency::kTcmScratch;
            PADDLE_ENFORCE_EQ(SupportsSegmentedTileCopyInput(*invocation->op, operand.operand_index, output_in_tcm),
                              true,
                              ::common::errors::InvalidArgument("unsupported segmented input"));
            const auto & domain   = operand.tensor->logical_domain;
            const auto   expected = static_region_elements(domain);
            int64_t      covered  = 0;
            for (size_t i = 0; i < operand.copy_sources.size(); ++i) {
                const auto & piece = operand.copy_sources[i];
                ProveOnGrid(piece.Validate(), indices, extents);
                ProveOnGrid(RegionContains(domain, piece.available_region), indices, extents);
                ProveOnGrid(RegionContains(piece.available_region, piece.StorageRegion()), indices, extents);
                ProveOnGrid(RegionContains(piece.StorageRegion(), piece.available_region), indices, extents);
                PADDLE_ENFORCE_EQ(piece.tensor->type() == operand.tensor->tensor->type(), true,
                                  ::common::errors::InvalidArgument("segmented input dtype mismatch"));
                const auto volume = static_region_elements(piece.available_region);
                PADDLE_ENFORCE_LE(volume, expected - covered,
                                  ::common::errors::InvalidArgument("segmented rectangles exceed the operand"));
                covered += volume;
                for (size_t j = 0; j < i; ++j) {
                    ProveOnGrid(framework::RegionIsEmpty(framework::IntersectRegions(
                        piece.available_region, operand.copy_sources[j].available_region)), indices, extents);
                }
            }
            PADDLE_ENFORCE_EQ(covered, expected,
                              ::common::errors::InvalidArgument("segmented rectangles leave an operand hole"));
        }
        for (const auto & access : operand.accesses) {
            const auto guard = AccessGuard(*invocation, operand.operand_index, access.access_id);
            ProveOnGrid(guard, indices, extents);
            proof->access_guards.emplace(access.access_id, ir::ir_utils::IRCopy(guard));
        }
    }
    // Capture only after every initial proof passed. One unsupported field
    // disables exact reuse for the entire invocation, preserving the old path.
    proof->facts = CaptureInvocationFacts(*invocation);
    proof->copy_source_facts.resize(invocation->operands.size());
    proof->segmented_logical_facts.resize(invocation->operands.size());
    for (size_t slot = 0; slot < invocation->operands.size(); ++slot) {
        const auto & pieces = invocation->operands[slot].copy_sources;
        auto & saved = proof->copy_source_facts[slot];
        saved.resize(pieces.size());
        if (!pieces.empty()) {
            auto & logical = proof->segmented_logical_facts[slot];
            logical.emplace();
            PADDLE_ENFORCE_EQ(CaptureStorageFacts(*invocation->operands[slot].tensor, &*logical), true,
                              ::common::errors::InvalidArgument("segmented logical input requires a static binding proof"));
        }
        for (size_t i = 0; i < pieces.size(); ++i) {
            PADDLE_ENFORCE_EQ(CaptureStorageFacts(pieces[i], &saved[i]), true,
                              ::common::errors::InvalidArgument("segmented leaf requires a static binding proof"));
        }
    }
    proof->copy_destination_facts.resize(invocation->outputs.size());
    proof->segmented_output_logical_facts.resize(invocation->outputs.size());
    for (size_t slot = 0; slot < invocation->outputs.size(); ++slot) {
        const auto & pieces = invocation->outputs[slot].copy_destinations;
        auto &       saved  = proof->copy_destination_facts[slot];
        saved.resize(pieces.size());
        if (!pieces.empty()) {
            auto & logical = proof->segmented_output_logical_facts[slot];
            logical.emplace();
            PADDLE_ENFORCE_EQ(
                CaptureStorageFacts(invocation->outputs[slot].storage, &*logical), true,
                ::common::errors::InvalidArgument("segmented logical output requires a static binding proof"));
        }
        for (size_t i = 0; i < pieces.size(); ++i) {
            PADDLE_ENFORCE_EQ(
                CaptureStorageFacts(pieces[i], &saved[i]), true,
                ::common::errors::InvalidArgument("segmented destination leaf requires a static binding proof"));
        }
    }
    invocation->coverage = std::move(proof);
}

void VerifyWholeOutput(const OpTileInvocation & invocation, uint32_t output_index) {
    VerifyOutputCoverage(invocation, output_index);
    const auto & coverage = RequireCoverage(invocation);
    const auto & output = RequireOutput(invocation, output_index);
    const auto complete = Both(RegionContains(output.iteration_region, output.storage.logical_domain),
                               RegionContains(output.defined_region, output.storage.logical_domain));
    // The surrounding nonempty guard prevents calls from inactive workers.
    // A merely valid partial output is insufficient for a whole-vector ABI.
    ProveOnGrid(ir::Or::Make(framework::RegionIsEmpty(output.iteration_region), complete),
                coverage.indices, coverage.extents);
}

void VerifyWholeOperand(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id,
                        const framework::TensorRegion & full_domain) {
    VerifyOperandAccess(invocation, operand_index, access_id);
    const auto & coverage = RequireCoverage(invocation);
    const auto & operand = RequireTensorOperand(invocation, operand_index);
    const auto & access = RequireOperandAccess(operand, access_id);
    for (const auto & axis : access.input_axes) {
        PADDLE_ENFORCE_EQ(axis.kind == framework::AxisAccessKind::kFull, true,
                          ::common::errors::InvalidArgument("whole operand requires full-axis access"));
    }
    const auto & storage = *operand.tensor;
    auto complete = Both(RegionContains(storage.logical_domain, full_domain),
                         RegionContains(full_domain, storage.logical_domain));
    complete = Both(complete, Both(storage.Contains(full_domain), RegionContains(storage.available_region, full_domain)));
    const auto & output = RequireOutput(invocation, access.output_index);
    ProveOnGrid(ir::Or::Make(framework::RegionIsEmpty(output.iteration_region), complete),
                coverage.indices, coverage.extents);
}

void VerifyOperandAccess(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id) {
    const auto & coverage = RequireCoverage(invocation);
    const auto & operand = RequireTensorOperand(invocation, operand_index);
    const auto & access = RequireOperandAccess(operand, access_id);
    PADDLE_ENFORCE_LT(operand_index, coverage.copy_source_facts.size(),
                      ::common::errors::InvalidArgument("operand has no segmented binding proof"));
    const auto & logical = coverage.segmented_logical_facts[operand_index];
    if (logical) {
        PADDLE_ENFORCE_EQ(MatchesStorageFacts(*operand.tensor, *logical), true,
                          ::common::errors::InvalidArgument("segmented logical input changed after coverage verification"));
    }
    const auto & saved = coverage.copy_source_facts[operand_index];
    PADDLE_ENFORCE_EQ(operand.copy_sources.size(), saved.size(),
                      ::common::errors::InvalidArgument("segmented source count changed after coverage verification"));
    for (size_t i = 0; i < saved.size(); ++i) {
        PADDLE_ENFORCE_EQ(MatchesStorageFacts(operand.copy_sources[i], saved[i]), true,
                          ::common::errors::InvalidArgument("segmented source changed after coverage verification"));
    }
    const auto found = coverage.access_guards.find(access_id);
    PADDLE_ENFORCE_NE(found, coverage.access_guards.end(),
                      ::common::errors::InvalidArgument("operand access has no bound coverage proof"));
    const bool unchanged = coverage.facts
                               ? MatchesOperandFacts(invocation.operands[operand_index],
                                                     coverage.facts->operands[operand_index])
                               : ir::ir_utils::IRCompare(AccessGuard(invocation, operand_index, access_id), found->second);
    PADDLE_ENFORCE_EQ(unchanged, true,
                      ::common::errors::InvalidArgument("operand binding changed after coverage verification"));
    VerifyOutputCoverage(invocation, access.output_index);
}

void VerifyBlockAccess(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id,
                       const NormalizedWindow2D & normalized) {
    VerifyOperandAccess(invocation, operand_index, access_id);
    // Whole-invocation coverage does not prove newly introduced block or
    // fixed-coordinate predicates. Every certified loop ordinal must establish
    // these predicates on the same frozen worker/tile grid.
    ProveBlockPredicate(normalized.required_guard, RequireCoverage(invocation));
}

void VerifyInvocationPredicate(const OpTileInvocation & invocation, const ir::Expr & predicate) {
    ProveBlockPredicate(predicate, RequireCoverage(invocation));
}

void VerifyPointwiseAccess(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id,
                           const framework::TensorRegion & output_block, const NormalizedPointwiseSpan & normalized) {
    VerifyOperandAccess(invocation, operand_index, access_id);
    const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, operand_index), access_id);
    const auto & coverage = RequireCoverage(invocation);
    ProveBlockPredicate(RegionContains(RequireOutput(invocation, access.output_index).iteration_region, output_block),
                         coverage);
    ProveBlockPredicate(normalized.required_guard, coverage);
}

void VerifyStorageCopyCoverage(const TileStorageView & source, const TileOutput & destination,
                               const std::vector<ir::Var> & indices, const std::vector<int64_t> & extents) {
    PADDLE_ENFORCE_EQ(indices.size(), extents.size(),
                      ::common::errors::InvalidArgument("copy proof grid rank mismatch"));
    for (const auto extent : extents) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("copy proof grid must be nonempty"));
    }
    const auto copied = framework::IntersectRegions(destination.iteration_region, destination.defined_region);
    ProveOnGrid(OutputGuard(destination), indices, extents);
    ProveOnGrid(source.RequireAvailableRegion(copied), indices, extents);
}

}  // namespace cinn::hlir::spe
