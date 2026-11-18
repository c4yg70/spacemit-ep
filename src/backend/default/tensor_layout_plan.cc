// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/tensor_layout_plan.h"

#include "backend/default/ir_adapter.h"
#include "backend/default/operator_item.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace spacemit::operator_impl {
namespace {
core::SpineDims Shape(pir::Value value) {
    return common::vectorize<int64_t>(value.type().dyn_cast<pir::DenseTensorType>().dims());
}

core::SpineDType DType(pir::Value value) {
    return cinn::tile_compiler::PirTypeToSpineDType(value.type().dyn_cast<pir::DenseTensorType>().dtype());
}

bool Concrete(pir::Value value) {
    const auto shape = Shape(value);
    return std::all_of(shape.begin(), shape.end(), [](int64_t d) { return d >= 0; });
}

bool SingletonViewPath(pir::Value source, pir::Value destination) {
    // Placeholder -1 extents do not establish dimension equality. Only these
    // operation semantics guarantee that dynamic nonunit axes are preserved.
    auto value = destination;
    while (value != source) {
        const auto * op = value.defining_op();
        if (!op || (op->name() != "pd_op.assign" && op->name() != "pd_op.squeeze" && op->name() != "pd_op.unsqueeze")) {
            return false;
        }
        value = op->operand_source(0);
    }
    const auto from = Shape(source), to = Shape(destination);
    return from.empty() || to.empty() || from.back() == to.back();
}
}  // namespace

pir::Value TensorLayoutPlan::Root(pir::Value value) const {
    while (recipes_.at(value).parent) {
        value = recipes_.at(value).parent;
    }
    return value;
}

bool TensorLayoutPlan::Exact(pir::Value a, pir::Value b) const {
    const auto exact_root = [&](pir::Value value) {
        while (recipes_.at(value).parent && recipes_.at(value).axis < 0) {
            value = recipes_.at(value).parent;
        }
        return value;
    };
    return exact_root(a) == exact_root(b);
}

bool TensorLayoutPlan::Disjoint(pir::Value a, pir::Value b) const {
    if (Root(a) != Root(b)) {
        return true;
    }
    // Different children of the same admitted partition have disjoint logical
    // coordinates even when their enclosing physical address spans intersect.
    for (auto x = a; recipes_.at(x).parent; x = recipes_.at(x).parent) {
        const auto & left = recipes_.at(x);
        if (left.axis < 0) {
            continue;
        }
        for (auto y = b; recipes_.at(y).parent; y = recipes_.at(y).parent) {
            const auto & right = recipes_.at(y);
            if (left.partition == right.partition && left.section != right.section) {
                return true;
            }
        }
    }
    return false;
}

bool TensorLayoutPlan::Compact(pir::Value value) const {
    const auto & recipe = recipes_.at(value);
    if (!recipe.parent) {
        return true;
    }
    if (!Compact(recipe.parent)) {
        return false;
    }
    if (recipe.axis <= 0) {
        return true;
    }
    const auto shape = Shape(recipe.parent);
    return std::all_of(shape.begin(), shape.end() - 1, [](int64_t d) { return d == 1; });
}

bool TensorLayoutPlan::Reshapeable(pir::Value source, pir::Value destination) const {
    if (DType(source) != DType(destination)) {
        return false;
    }
    if (Compact(source)) {
        return true;
    }
    // Inserting/removing statically unit axes preserves every physical chunk
    // for all accepted dynamic extents. Other dynamic reshapes materialize.
    if (SingletonViewPath(source, destination)) {
        return true;
    }
    const auto * op = destination.defining_op();
    if (pir::IsInplaceConvAdd(op) && op->operand_source(9) == source) {
        return true;
    }
    if (!Concrete(source) || !Concrete(destination)) {
        return false;
    }
    try {
        std::unordered_map<pir::Value, Resolved> cache;
        TensorLayout                             mapped;
        return ResolveOne(source, cache).layout.TryReshape(Shape(destination), DType(destination), mapped);
    } catch (const std::exception &) {
        return false;
    }
}

bool TensorLayoutPlan::Valid() const {
    // Validate fixed external ownership and physical-view representability
    // before committing a candidate, so valid graphs keep their copy fallback.
    std::unordered_map<pir::Value, pir::Value> boundary;
    for (auto value : values_) {
        std::unordered_set<pir::Value> seen;
        for (auto p = value; p; p = recipes_.at(p).parent) {
            if (!seen.insert(p).second) {
                return false;
            }
        }
    }
    for (auto value : borrowed_) {
        if (Root(value) != value) {
            return false;
        }
    }
    for (auto value : outputs_) {
        const auto root = Root(value);
        if (borrowed_.count(root) || !Compact(value) || !Exact(value, root)) {
            return false;
        }
        if (!boundary.emplace(root, value).second) {
            return false;
        }
    }
    for (const auto & [value, recipe] : recipes_) {
        if (!recipe.parent) {
            continue;
        }
        if (recipe.axis < 0 && !Reshapeable(recipe.parent, value)) {
            return false;
        }
        if (recipe.axis >= 0 && recipe.slice_shape != value) {
            // Relocating an exact-view producer is legal only if its shape
            // preserves the assigned slice mapping for every accepted shape.
            if (recipe.axis == 0 && Compact(recipe.parent)) {
                continue;
            }
            if (SingletonViewPath(value, recipe.slice_shape)) {
                continue;
            }
            if (!Concrete(recipe.slice_shape) || !Concrete(value)) {
                return false;
            }
            try {
                std::unordered_map<pir::Value, Resolved> cache;
                ResolveOne(value, cache);
            } catch (const std::exception &) {
                return false;
            }
        }
    }
    // Every real write must be disjoint from other reads in that item. The
    // only overlapping executable mapping admitted here is fused ConvAdd's
    // exact residual; ordinary elementwise operations never acquire in-place
    // storage as a side effect of joining groups.
    for (auto * operation : operations_) {
        if (AliasOnly(operation)) {
            continue;
        }
        for (auto output : operation->results()) {
            for (uint32_t i = 0; i < operation->num_operands(); ++i) {
                const auto input = operation->operand_source(i);
                if (!input || Disjoint(input, output)) {
                    continue;
                }
                if (!(pir::IsInplaceConvAdd(operation) && i == 9 && Exact(input, output))) {
                    return false;
                }
            }
        }
        if (!pir::IsInplaceConvAdd(operation)) {
            continue;
        }
        const auto residual = operation->operand_source(9), result = operation->result(0);
        if (borrowed_.count(Root(residual))) {
            return false;
        }
        // Track versions through alias-only views/slices, but stop at a real
        // write. Later readers of the result version are expected; readers of
        // any overlapping old version must keep the new relationship out.
        std::unordered_set<pir::Value> new_version{ result };
        bool                           after = false;
        for (auto * later : operations_) {
            if (later == operation) {
                after = true;
                continue;
            }
            if (!after) {
                continue;
            }
            bool derives_new = false;
            for (auto input : later->operands_source()) {
                if (!input) {
                    continue;
                }
                derives_new = derives_new || new_version.count(input);
                if (!new_version.count(input) && !Disjoint(input, residual)) {
                    return false;
                }
            }
            if (AliasOnly(later) && derives_new) {
                for (auto output : later->results()) {
                    new_version.insert(output);
                }
            }
            if (pir::IsInplaceConvAdd(later) && new_version.count(later->operand_source(9))) {
                new_version.insert(later->result(0));
            }
        }
        for (auto output : outputs_) {
            if (!new_version.count(output) && !Disjoint(output, residual)) {
                return false;
            }
        }
    }
    return true;
}

void TensorLayoutPlan::Analyze(const cinn::tile_compiler::SpineGraphImportResult & imported) {
    SPINE_EXPECT(recipes_.empty(), "Default tensor layouts are analyzed once");
    outputs_       = imported.outputs;
    const auto add = [&](pir::Value value) {
        if (value && recipes_.emplace(value, Recipe{}).second) {
            values_.push_back(value);
        }
    };
    for (auto value : imported.inputs) {
        add(value);
        borrowed_.insert(value);
    }
    for (auto value : imported.initializers) {
        add(value);
        borrowed_.insert(value);
    }
    for (auto & op : *imported.program->block()) {
        for (auto value : op.operands_source()) {
            add(value);
        }
        for (auto value : op.results()) {
            add(value);
        }
        if (op.isa<paddle::dialect::ModuleInitOp>()) {
            for (auto value : op.results()) {
                borrowed_.insert(value);
            }
        } else {
            operations_.push_back(&op);
        }
    }
    // Preserve the established exact view / ConvAdd contract first. New
    // slice candidates are transactional and cannot invalidate those versions.
    for (auto * op : operations_) {
        if (pir::IsBufferView(op)) {
            if (Reshapeable(op->operand_source(0), op->result(0))) {
                recipes_.at(op->result(0)).parent = op->operand_source(0);
                aliases_.insert(op);
            }
        } else if (pir::IsInplaceConvAdd(op)) {
            recipes_.at(op->result(0)).parent = op->operand_source(9);
        }
    }
    SPINE_EXPECT(Valid(), "Default invalid existing view or inplace residual lifetime");
    for (auto * op : operations_) {
        const bool split = op->name() == "pd_op.split", concat = op->name() == "pd_op.concat";
        if (!split && !concat) {
            continue;
        }
        auto       value = split ? op->operand_source(0) : op->result(0);
        const auto rank  = int64_t(Shape(value).size());
        int64_t    axis  = IRAdapter(op, IRHandleType::kPirOperation).Int("axis", 0);
        if (axis < 0) {
            axis += rank;
        }
        if (!rank || (axis != 0 && axis != rank - 1)) {
            continue;
        }
        std::vector<std::pair<pir::Value, Recipe>> saved;
        const auto                                 assign = [&](pir::Value changed, Recipe next) {
            auto & current = recipes_.at(changed);
            saved.emplace_back(changed, std::move(current));
            current = std::move(next);
        };
        bool                    admitted = true;
        std::vector<pir::Value> prefix;
        if (split) {
            for (uint32_t i = 0; i < op->num_results(); ++i) {
                const auto output = op->result(i);
                assign(output, { value, output, prefix, op, axis, i });
                prefix.push_back(output);
            }
        } else {
            // Rejoining an existing complete partition needs no relocation.
            const auto & first  = recipes_.at(op->operand_source(0));
            bool         rejoin = first.axis == axis && first.section == 0 && first.partition &&
                          first.partition->name() == "pd_op.split" &&
                          first.partition->num_results() == op->num_operands();
            for (uint32_t i = 0; rejoin && i < op->num_operands(); ++i) {
                const auto & part = recipes_.at(op->operand_source(i));
                rejoin            = part.partition == first.partition && part.section == i;
            }
            if (rejoin) {
                auto next   = recipes_.at(value);
                next.parent = first.parent;
                assign(value, std::move(next));
            } else {
                std::unordered_set<pir::Value> moved;
                for (uint32_t i = 0; i < op->num_operands(); ++i) {
                    const auto input = op->operand_source(i), root = Root(input);
                    if (!Exact(input, root) || borrowed_.count(root) || !moved.insert(root).second ||
                        root == Root(value)) {
                        admitted = false;
                        break;
                    }
                    assign(root, { value, input, prefix, op, axis, i });
                    prefix.push_back(input);
                }
            }
        }
        aliases_.insert(op);
        if (!admitted || !Valid()) {
            for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
                recipes_.at(it->first) = std::move(it->second);
            }
            aliases_.erase(op);
        }
    }
    std::unordered_map<pir::Value, size_t> indices;
    for (auto value : values_) {
        const auto root           = Root(value);
        const auto [it, inserted] = indices.emplace(root, groups_.size());
        if (inserted) {
            groups_.push_back({ root });
        }
        groups_[it->second].members.push_back(value);
    }
    size_t position = 0;
    for (auto & op : *imported.program->block()) {
        for (auto value : op.operands_source()) {
            if (value) {
                groups_[indices.at(Root(value))].end = position + 1;
            }
        }
        for (auto value : op.results()) {
            auto & group = groups_[indices.at(Root(value))];
            group.begin  = std::min(group.begin, position);
            group.end    = std::max(group.end, position + 1);
        }
        ++position;
    }
}

const TensorLayoutPlan::Resolved & TensorLayoutPlan::ResolveOne(
    pir::Value                                 value,
    std::unordered_map<pir::Value, Resolved> & cache) const {
    const auto found = cache.find(value);
    if (found != cache.end()) {
        return found->second;
    }
    const auto & recipe = recipes_.at(value);
    Resolved     result{ value, TensorLayout(Shape(value), DType(value)), 0 };
    if (recipe.parent) {
        const auto & parent = ResolveOne(recipe.parent, cache);
        result.root         = parent.root;
        result.offset       = parent.offset;
        if (recipe.axis < 0) {
            SPINE_EXPECT(parent.layout.TryReshape(Shape(value), DType(value), result.layout),
                         "Default resolved view violates its compiled mapping");
        } else {
            int64_t start = 0;
            for (auto section : recipe.prefix) {
                start = TensorLayout::Add(start, Shape(section).at(recipe.axis));
            }
            // For singleton first axes the normalized pitch may omit an outer
            // gap, but the only nonempty section starts at zero in that case.
            const auto pitch = parent.layout.strides.at(recipe.axis);
            result.offset    = TensorLayout::Add(result.offset, TensorLayout::Multiply(start, pitch));
            TensorLayout slice(Shape(recipe.slice_shape), DType(value), parent.layout.strides.data());
            SPINE_EXPECT(slice.TryReshape(Shape(value), DType(value), result.layout),
                         "Default producer cannot represent its compiled destination slice");
        }
    }
    return cache.emplace(value, std::move(result)).first->second;
}

std::unordered_map<pir::Value, TensorLayoutPlan::Resolved> TensorLayoutPlan::Resolve() const {
    std::unordered_map<pir::Value, Resolved> resolved;
    for (auto value : values_) {
        ResolveOne(value, resolved);
    }
    for (const auto & [value, result] : resolved) {
        const auto & owner = resolved.at(result.root);
        SPINE_EXPECT(
            result.layout.span == 0 || TensorLayout::Add(result.offset, result.layout.span) <= owner.layout.span,
            "Default tensor slice exceeds its storage owner");
    }
    return resolved;
}
}  // namespace spacemit::operator_impl
