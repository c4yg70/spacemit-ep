// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/tensor_view_canonicalize_pass.h"

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using namespace static_tensor;

bool DeclaredRoles(Operation * op) {
    return op && paddle::dialect::GetReshapeResultRoles(op).has_value();
}

Value MakeReshape(Operation * anchor, Block & block, Value input) {
    AttributeMap attrs;
    std::vector<Attribute> dims;
    for (auto d : ValueDims(anchor->result(0))) dims.push_back(Int64Attribute::get(anchor->ir_context(), d));
    attrs["shape"] = ArrayAttribute::get(anchor->ir_context(), dims);
    if (DeclaredRoles(anchor)) attrs[paddle::dialect::kReshapeResultRolesAttr] = anchor->attribute(paddle::dialect::kReshapeResultRolesAttr);
    return CreateOpBefore(anchor, block, "pd_op.reshape", {input}, attrs, anchor->result(0).type())->result(0);
}

// A merged axis owns an ordered sequence of original axes. Prove the final
// order after the outer transpose, ignoring unit axes which move no elements.
bool RoundTrip(Operation * outer, const QuantizationContext * constants, Value * input) {
    Dims last_perm, first_perm;
    if (!Permutation(outer, &last_perm)) return false;
    auto * reshape = outer->operand_source(0).defining_op();
    if (!Reshape(reshape, constants) || DeclaredRoles(reshape)) return false;
    auto * first = reshape->operand_source(0).defining_op();
    if (!Permutation(first, &first_perm)) return false;
    const auto source = ValueDims(first->operand_source(0));
    const auto middle = ValueDims(reshape->result(0));
    Dims axes;
    for (auto i : first_perm) if (source[i] != 1) axes.push_back(i);
    std::vector<Dims> groups(middle.size());
    size_t cursor = 0;
    for (size_t i = 0; i < middle.size(); ++i) {
        int64_t product = 1;
        while (product < middle[i] && cursor < axes.size()) {
            const auto axis = axes[cursor++];
            if (middle[i] % product || source[axis] > middle[i]/product) return false;
            product *= source[axis];
            groups[i].push_back(axis);
        }
        if (product != middle[i]) return false;
    }
    if (cursor != axes.size()) return false;
    Dims final_axes, original_axes;
    for (auto i : last_perm) final_axes.insert(final_axes.end(), groups[i].begin(), groups[i].end());
    for (size_t i = 0; i < source.size(); ++i) if (source[i] != 1) original_axes.push_back(i);
    if (final_axes != original_axes) return false;
    *input = first->operand_source(0);
    return true;
}

bool Rewrite(Operation * op, Block & block, const QuantizationContext * constants, std::vector<Value> * outputs) {
    Value input;
    if (IsNamed(op, "pd_op.transpose")) {
        Dims perm;
        if (!Permutation(op, &perm)) return false;
        const auto dims = ValueDims(op->operand_source(0));
        Dims nonunit;
        for (auto i : perm) if (dims[i] != 1) nonunit.push_back(i);
        if (std::is_sorted(nonunit.begin(), nonunit.end())) input = op->operand_source(0);
        else if (!RoundTrip(op, constants, &input)) return false;
    } else if (Reshape(op, constants)) {
        input = op->operand_source(0);
        bool changed = false;
        while (Reshape(input.defining_op(), constants) && !DeclaredRoles(input.defining_op())) {
            input = input.defining_op()->operand_source(0);
            changed = true;
        }
        if (!DeclaredRoles(op) && input.type() == op->result(0).type()) {
            ReplaceValueAndOutputs(op->result(0), input, outputs);
            op->Erase();
            return true;
        }
        if (!changed) return false;
    } else return false;
    const auto result = (!DeclaredRoles(op) && input.type() == op->result(0).type()) ? input : MakeReshape(op, block, input);
    ReplaceValueAndOutputs(op->result(0), result, outputs);
    op->Erase();
    return true;
}

class TensorViewCanonicalizePass : public Pass {
  public:
    TensorViewCanonicalizePass() : Pass("tensor_view_canonicalize_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
        // Only replace the current endpoint. Intermediates can be exported or
        // shared and remain alive until the output-aware DCE proves otherwise.
        bool changed;
        do {
            changed = false;
            for (auto it = block.begin(); it != block.end();) {
                auto * op = &*it++;
                changed |= Rewrite(op, block, constants, outputs);
            }
        } while (changed);
    }
};
}  // namespace
std::unique_ptr<Pass> CreateTensorViewCanonicalizePass() { return std::make_unique<TensorViewCanonicalizePass>(); }
}  // namespace pir
