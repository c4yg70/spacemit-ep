// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/adjacent_reduction_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include <algorithm>
#include <numeric>

namespace pir {
namespace {
bool ReadReduction(Operation * op, std::vector<int64_t> * axes, bool * keep) {
    if (!op || (op->name() != "pd_op.mean" && op->name() != "pd_op.max") ||
        op->num_operands() != 1 || !op->operand_source(0) || op->num_results() != 1) return false;
    const auto dtype = ValueDtype(op->operand_source(0));
    if ((!dtype.isa<Float32Type>() && !dtype.isa<Float16Type>()) || ValueDtype(op->result(0)) != dtype) return false;
    const auto flag = op->attribute("keepdim");
    if (flag && !flag.isa<BoolAttribute>()) return false;
    *keep = flag && flag.dyn_cast<BoolAttribute>().data();
    if (const auto attr = op->attribute("axis")) {
        auto values = ReadIntegerArrayAttr(attr);
        if (!values) return false;
        *axes = std::move(*values);
    }
    const auto rank = int64_t(ValueDims(op->operand_source(0)).size());
    if (axes->empty()) {
        axes->resize(rank);
        std::iota(axes->begin(), axes->end(), 0);
    }
    for (auto & axis : *axes) {
        if (axis < -rank || axis >= rank) return false;
        if (axis < 0) axis += rank;
    }
    std::sort(axes->begin(), axes->end());
    return std::adjacent_find(axes->begin(), axes->end()) == axes->end();
}

class AdjacentReductionFusionPass final : public Pass {
  public:
    AdjacentReductionFusionPass() : Pass("adjacent_reduction_fusion_pass", 1) {}
    void Run(Operation * module) override {
        if (!::pir::GraphOutputs(*this)) return;
        const auto & outputs = *::pir::GraphOutputs(*this);
        auto & block = module->dyn_cast<ModuleOp>().block();
        for (auto it = block.begin(); it != block.end();) {
            auto * second = &*it++;
            std::vector<int64_t> first_axes, second_axes;
            bool first_keep, second_keep;
            if (!ReadReduction(second, &second_axes, &second_keep)) continue;
            const auto intermediate = second->operand_source(0);
            auto * first = intermediate.defining_op();
            if (!ReadReduction(first, &first_axes, &first_keep) || first->name() != second->name() ||
                first_keep != second_keep || !intermediate.HasOneUse() ||
                std::find(outputs.begin(), outputs.end(), intermediate) != outputs.end()) continue;
            const auto input = first->operand_source(0);
            const auto input_shape = ValueDims(input);
            std::vector<int64_t> surviving;
            for (int64_t axis = 0; axis < int64_t(input_shape.size()); ++axis) {
                if (first_keep || !std::binary_search(first_axes.begin(), first_axes.end(), axis)) surviving.push_back(axis);
            }
            bool valid = true;
            for (auto & axis : second_axes) {
                if (axis >= int64_t(surviving.size())) { valid = false; break; }
                axis = surviving[axis];
            }
            if (!valid) continue;
            auto merged = first_axes;
            merged.insert(merged.end(), second_axes.begin(), second_axes.end());
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
            // Shared canonicalization must preserve TileCompiler's contiguous
            // reduction span even when Default can execute arbitrary axes.
            bool consecutive = true;
            for (size_t i = 1; i < merged.size(); ++i) consecutive &= merged[i] == merged[i - 1] + 1;
            if (!consecutive) continue;
            std::vector<int64_t> expected;
            for (size_t axis = 0; axis < input_shape.size(); ++axis) {
                if (!std::binary_search(merged.begin(), merged.end(), int64_t(axis))) expected.push_back(input_shape[axis]);
                else if (second_keep) expected.push_back(1);
            }
            if (expected != ValueDims(second->result(0))) continue;
            std::vector<Attribute> values;
            for (auto axis : merged) values.push_back(Int64Attribute::get(second->ir_context(), axis));
            second->set_attribute("axis", ArrayAttribute::get(second->ir_context(), values));
            second->erase_attribute("axes");
            second->operand(0).set_source(input);
            // Keep the second SSA result and its external handles intact.
            // Only the unobserved, single-use intermediate is removed.
            first->Erase();
        }
    }
};
}  // namespace
std::unique_ptr<Pass> CreateAdjacentReductionFusionPass() { return std::make_unique<AdjacentReductionFusionPass>(); }
}  // namespace pir
