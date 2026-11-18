// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/scalar_gather_to_slice_pass.h"

#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {

// Index bytes must not pass through QuantizationContext::Read's floating path.
// The explicit logical-scalar marker is checked separately from unit storage.
bool ScalarIndex(Value value, const QuantizationContext * constants, int64_t * index) {
    if (!constants || !constants->IsInitializer(value)) return false;
    const auto * bytes = constants->Find(value);
    const auto dtype = ValueDtype(value);
    if (dtype.isa<Int64Type>() && bytes && bytes->size() == sizeof(int64_t)) {
        std::memcpy(index, bytes->data(), sizeof(int64_t));
        return true;
    }
    if (dtype.isa<Int32Type>() && bytes && bytes->size() == sizeof(int32_t)) {
        int32_t v;
        std::memcpy(&v, bytes->data(), sizeof(v));
        *index = v;
        return true;
    }
    return false;
}

bool Rewrite(Operation * op, Block & block, const QuantizationContext * constants,
             std::vector<Value> * outputs) {
    if (!IsNamed(op, "pd_op.gather")) return false;
    const auto scalar = op->attribute("index_is_scalar").dyn_cast<BoolAttribute>();
    if (!scalar || !scalar.data()) return false;
    for (const auto & item : op->attributes()) {
        if (item.first != "axis" && item.first != "index_is_scalar" && item.first != "sym_shape_str") return false;
    }
    try {
        paddle::dialect::ValidateGatherOperation(*op);
    } catch (const std::invalid_argument &) {
        // A canonicalization must not make malformed input appear well formed.
        return false;
    }
    const auto data = op->operand_source(0), result = op->result(0);
    const auto input_type = data.type().cast<DenseTensorType>();
    const auto result_type = result.type().cast<DenseTensorType>();
    if (input_type.lod() != result_type.lod() || input_type.offset() != result_type.offset()) return false;
    auto shape = ValueDims(data);
    const auto axis = paddle::dialect::GatherAxis(op->attributes(), shape.size());
    int64_t index;
    if (!ScalarIndex(op->operand_source(1), constants, &index) || index < -shape[axis] || index >= shape[axis]) return false;
    if (index < 0) index += shape[axis];
    auto * ctx = op->ir_context();
    if (!ctx->GetRegisteredOpInfo("pd_op.slice") || !ctx->GetRegisteredOpInfo("pd_op.reshape")) return false;
    const auto array = [ctx](const std::vector<int64_t> & values) {
        std::vector<Attribute> attrs;
        for (auto value : values) attrs.push_back(Int64Attribute::get(ctx, value));
        return ArrayAttribute::get(ctx, attrs);
    };
    shape[axis] = 1;
    const auto slice_type = DenseTensorType::get(ctx, input_type.dtype(), common::make_ddim(shape),
                                                input_type.data_layout(), input_type.lod(), input_type.offset());
    const auto slice = CreateOpBefore(op, block, "pd_op.slice", {data},
        {{"starts", array({index})}, {"ends", array({index+1})}, {"axes", array({axis})}, {"strides", array({1})}},
        slice_type)->result(0);
    const auto reshape = CreateOpBefore(op, block, "pd_op.reshape", {slice},
        {{"shape", array(ValueDims(result))}}, result.type())->result(0);
    ReplaceValueAndOutputs(result, reshape, outputs);
    op->Erase();
    return true;
}

class ScalarGatherToSlicePass : public Pass {
  public:
    ScalarGatherToSlicePass() : Pass("scalar_gather_to_slice_pass", 2) {}
    void Run(Operation * module) override {
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        const auto * constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;
        for (auto it = block.begin(); it != block.end();) Rewrite(&*it++, block, constants, outputs);
    }
};
}  // namespace
std::unique_ptr<Pass> CreateScalarGatherToSlicePass() { return std::make_unique<ScalarGatherToSlicePass>(); }
}  // namespace pir
