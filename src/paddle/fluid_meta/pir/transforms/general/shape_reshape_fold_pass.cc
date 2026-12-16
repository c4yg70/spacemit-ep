// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"

#include "paddle/common/shape_expression.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/interface/infer_symbolic_shape/infer_symbolic_shape.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

// The early pass visits only dependencies of a target being proved. Reuse
// each operation's symbolic rule, before observing any later residual joins.
// No whole-program type propagation is allowed during deferred preparation.
bool Prove(Value value, InferSymbolicShapeContext & context) {
    if (!value || !value.type()) return false;
    if (context.HasShapeOrDataForValue(value)) return true;
    auto * op = value.defining_op();
    if (!op || op->num_regions()) return false;
    auto interface = op->dyn_cast<InferSymbolicShapeInterface>();
    if (!interface) return false;
    for (auto input : op->operands_source())
        if (input && !Prove(input, context)) return false;
    return interface.InferSymbolicShape(&context) && context.HasShapeOrDataForValue(value);
}

bool TryFoldReshape(Operation * op, Block & block, InferSymbolicShapeContext & context, std::vector<Value> * outputs) {
    if (!IsNamed(op, "pd_op.reshape") || op->HasAttribute("shape") || op->num_operands() != 2 ||
        !op->operand_source(0) || !op->operand_source(1) || op->num_results() != 1) return false;

    const auto input = op->operand_source(0), target = op->operand_source(1);
    if (!Prove(target, context)) return false;
    const auto & entry = context.GetShapeOrDataForValue(target);
    if (!entry.isa<symbol::TensorShapeOrDataDimExprs>() || entry.shape().size() != 1 || !entry.data() ||
        entry.data()->size() > ::common::DDim::kMaxRank) return false;
    // Proving the data path can introduce constraints and simplify earlier
    // expressions. Read both operands again after it has finished.
    if (!Prove(input, context)) return false;
    const auto & dims = context.GetShapeOrDataForValue(input).shape();
    const auto & terms = *context.GetShapeOrDataForValue(target).data();
    const auto integer = [](const symbol::DimExpr & term) -> std::optional<int64_t> {
        if (!term.isa<int64_t>()) return std::nullopt;
        return term.Get<int64_t>();
    };
    const auto same_axis = [&](const symbol::DimExpr & term, size_t axis) {
        return context.IsEqual(term, dims[axis]);
    };
    const auto allow = op->attribute("allowzero");
    const bool literal_zero = allow && (allow.isa<BoolAttribute>() ? allow.dyn_cast<BoolAttribute>().data() :
                                                                     IntAttr(op, "allowzero") != 0);
    std::vector<int64_t> shape;
    namespace expr = ::common::shape_expr;
    if (expr::ReshapeTarget(terms, dims.size(), literal_zero, integer, same_axis, shape) != expr::Resolution::kStatic)
        return false;

    std::vector<Attribute> values;
    for (auto dim : shape) values.push_back(Int64Attribute::get(op->ir_context(), dim));
    auto attrs = op->attributes();
    attrs["shape"] = ArrayAttribute::get(op->ir_context(), values);
    attrs.erase("sym_shape_str");
    const auto types = paddle::dialect::InferMetaForOp("pd_op.reshape", {input}, attrs);
    if (types.size() != 1 || !types[0]) return false;
    auto * replacement = CreateOpBefore(op, block, "pd_op.reshape", {input}, attrs, types[0]);
    ReplaceValueAndOutputs(op->result(0), replacement->result(0), outputs);
    op->Erase();
    return true;
}

class ShapeReshapeFoldPass : public Pass {
  public:
    explicit ShapeReshapeFoldPass(bool * changed = nullptr, ShapeInputData * inputs = nullptr)
        : Pass("shape_reshape_fold_pass", 1), changed_(changed), inputs_(inputs) {}
    void Run(Operation * module) override {
        auto root = module->dyn_cast<ModuleOp>();
        auto & block = root.block();
        auto * outputs = ::pir::GraphOutputs(*this);
        const auto * constants = ::pir::GraphTensors(*this);
        auto context = ShapeAnalysisManager::Instance().Get(root.program()).NewInferenceContext(block);
        SeedShapeData(block, *context, constants, nullptr, inputs_);
        for (auto it = block.begin(); it != block.end();) {
            auto * op = &*it++;
            if (TryFoldReshape(op, block, *context, outputs) && changed_) *changed_ = true;
        }
    }
  private:
    bool * changed_;
    ShapeInputData * inputs_;
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateShapeReshapeFoldPass(bool * changed, ShapeInputData * inputs) {
    return std::make_unique<ShapeReshapeFoldPass>(changed, inputs);
}
}  // namespace pir

REGISTER_IR_PASS(shape_reshape_fold_pass, pir::ShapeReshapeFoldPass);
