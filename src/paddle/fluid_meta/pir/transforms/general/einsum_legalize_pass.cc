// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/einsum_legalize_pass.h"

#include "paddle/common/einsum_contraction.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {

void LegalizeEinsum(Operation * op, Block & block, std::vector<Value> * outputs) {
    if (!IsNamed(op, "pd_op.einsum") || op->num_operands() != 2 || op->num_results() != 1 ||
        !op->operand_source(0) || !op->operand_source(1)) return;
    const auto equation = op->attribute("equation").dyn_cast<StrAttribute>();
    const auto dtype = ValueDtype(op->operand_source(0));
    if (!equation || (!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) ||
        ValueDtype(op->operand_source(1)) != dtype || ValueDtype(op->result(0)) != dtype) return;
    const auto plan = ::common::PlanEinsumContraction(equation.AsString(),
        {ValueDims(op->operand_source(0)), ValueDims(op->operand_source(1))}, dtype.isa<Float16Type>() ? 2 : 4);
    if (!plan) return;
    const auto declared = ValueDims(op->result(0));
    if (declared.size() != plan->output_shape.size()) return;
    for (size_t i = 0; i < declared.size(); ++i) {
        if (declared[i] >= 0 && declared[i] != plan->output_shape[i]) return;
    }

    auto * ctx = op->ir_context();
    if (!ctx->GetRegisteredOpInfo("pd_op.matmul") || !ctx->GetRegisteredOpInfo("pd_op.transpose") ||
        !ctx->GetRegisteredOpInfo("pd_op.reshape")) return;
    const auto axis_array = [&](const std::vector<int64_t> & axes) {
        std::vector<Attribute> values;
        for (auto axis : axes) values.push_back(Int64Attribute::get(ctx, axis));
        return ArrayAttribute::get(ctx, values);
    };
    const auto emit = [&](const char * name, const std::vector<Value> & operands, const AttributeMap & attrs) {
        const auto types = paddle::dialect::InferMetaForOp(name, operands, attrs);
        return CreateOpBefore(op, block, name, operands, attrs, types.at(0))->result(0);
    };
    const auto transpose = [&](Value input, const std::vector<int64_t> & axes) {
        return axes.empty() ? input : emit("pd_op.transpose", {input}, {{"perm", axis_array(axes)}});
    };
    const auto reshape = [&](Value input, const std::vector<int64_t> & shape) {
        return ValueDims(input) == shape ? input : emit("pd_op.reshape", {input}, {{"shape", axis_array(shape)}});
    };

    std::vector<Value> matrices;
    for (const auto & operand : plan->operands) {
        matrices.push_back(reshape(transpose(op->operand_source(operand.input), operand.permutation), operand.matrix_shape));
    }
    const auto product = emit("pd_op.matmul", matrices, {{"transA", BoolAttribute::get(ctx, plan->operands[0].transpose)},
                                                        {"transB", BoolAttribute::get(ctx, plan->operands[1].transpose)}});
    CopySourceProvenance(op->result(0), product);
    const auto result = transpose(reshape(product, plan->expanded_shape), plan->output_permutation);
    ReplaceValueAndOutputs(op->result(0), result, outputs);
    op->Erase();
}

class EinsumLegalizePass : public Pass {
  public:
    EinsumLegalizePass() : Pass("einsum_legalize_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        for (auto it = block.begin(); it != block.end();) LegalizeEinsum(&*it++, block, outputs);
    }
};
}  // namespace

std::unique_ptr<Pass> CreateEinsumLegalizePass() { return std::make_unique<EinsumLegalizePass>(); }
}  // namespace pir
